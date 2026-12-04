# Cahier des charges (fictif, mais réaliste)

## Le besoin

Une entreprise (fictive) fournit à des hôpitaux de recherche un service d'analyse d'IRM cérébrales.
Les hôpitaux lui envoient des IRM par lots ; elle renvoie, pour chacune, un score d'aide à la recherche
sur le TDAH (jamais un diagnostic). Elle a peu de moyens : pas de carte graphique, une seule machine,
et personne pour s'occuper du modèle au quotidien.

## Ses exigences et ma réponse

| # | Exigence | Ma réponse | Où le voir |
| --- | --- | --- | --- |
| 1 | Recevoir et traiter les IRM des hôpitaux sans intervention | Pipeline par lots toutes les 5 min (Airflow) : collecte, préparation, score | Bloc 3, `dags/pipeline.py` |
| 2 | Servir le modèle par une API | API REST (FastAPI, Docker), par lots ou à la demande | `docs/api.md` |
| 3 | Mettre en service chaque changement de code sans risque | CI/CD : porte qualité, 45 tests, puis déploiement automatique | `.github/workflows/pipeline.yml` |
| 4 | Garder le modèle à jour quand de nouvelles données arrivent | Réentraînement automatique : dès 20 nouveaux patients diagnostiqués, ou 10 en cas de dérive / baisse de performance | `adhd/flow.py`, `adhd/automation.py` |
| 5 | Remplacer un modèle sans risque, et pouvoir revenir en arrière | Choix par règle, canary 10 %, A/B testing 50 / 50, promotion ou retour arrière automatiques ; versions MLflow | `adhd/rules.py`, MLflow |
| 6 | Être alerté si le modèle se dégrade | Dérive, performance (AUC), temps de réponse ; Evidently chaque jour ; alertes | Tableau de bord |
| 7 | Coût proche de zéro, maîtrisé | GPU Kaggle gratuit, inférence sur processeur, quota GPU et budget vérifiés avant chaque entraînement | `adhd/costs.py` |
| 8 | Respecter le RGPD et expliquer les résultats | Pseudonymisation, contrôle RGPD par le code, performance par hôpital mesurée en service, « hors distribution », cartes de sensibilité | `docs/model_card.md` |
| 9 | Pouvoir être repris par une équipe | Pull requests, porte qualité, CODEOWNERS, documentation, veille | `docs/equipe.md`, `docs/architecture.md` |
| 10 | Être utilisable par des personnes en situation de handicap | États jamais signalés par la seule couleur (icône + mot), titres sous les images, navigation au clavier, tout aussi disponible par l'API | `docs/accessibilite.md` |

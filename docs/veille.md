# Veille technologique

## Comment elle fonctionne (continue et automatique)

| Rythme | Quoi | Comment |
| --- | --- | --- |
| Chaque semaine | Nouvelles versions des bibliothèques Python, des images Docker et des actions GitHub | Dependabot ouvre une pull request par mise à jour (`.github/dependabot.yml`) |
| À chaque mise à jour proposée | Est-ce que ça casse quelque chose ? | La pull request passe la porte qualité et les 45 tests ; rien n'est fusionné sans tests verts |
| Chaque mois | Notes de version des outils clés (MLflow, Evidently, Airflow, MONAI, PyTorch) | Lecture, puis une ligne ajoutée au tableau ci-dessous |

Règle d'adoption : **on n'adopte une nouveauté que si les tests passent et si le gain est mesuré**
(temps, mémoire, coût ou sécurité), jamais parce qu'elle est récente.

## Ce que la veille a changé dans le projet

| Sujet | Source | Ce que j'en ai fait |
| --- | --- | --- |
| pandas 3.1 et numpy 2.5 proposés par Dependabot (30/11/2026) | Pull requests #8 et #9 | Refusés par les tests (incompatibles avec Evidently 0.7.17) ; versions figées à pandas 2.2.3 et numpy 2.2.6 |
| MLflow : étiquettes (« aliases ») à la place des anciennes étapes du registre | [Registre de modèles MLflow](https://mlflow.org/docs/latest/ml/model-registry/) | Les étiquettes `champion` / `challenger` pilotent tout le déploiement |
| Evidently 0.7 : nouvelle façon d'écrire un rapport | [Evidently](https://docs.evidentlyai.com/) | Rapport de dérive réécrit avec la nouvelle interface, dans sa propre boîte Docker |
| Airflow 3 : authentification simple réservée au développement | [Airflow 3.3.2](https://airflow.apache.org/docs/apache-airflow/3.3.2/core-concepts/auth-manager/simple/index.html) | Interface Airflow accessible seulement depuis la machine |
| GitHub Actions : un runner privé ne doit pas exécuter de code non vérifié | [GitHub Actions](https://docs.github.com/en/actions) | Une pull request ne déploie jamais ; déploiement seulement depuis `main` |
| PyTorch : précision mixte | [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) | Utilisée sur le GPU de Kaggle (format choisi selon la carte) pour réduire mémoire et temps |
| MONAI 1.5 pour la préparation des IRM | [MONAI](https://docs.monai.io/) | Version figée ; contrôle que la préparation donne les mêmes volumes qu'avant |

## À surveiller ensuite

- LLMOps : non utilisé ici (pas de modèle de langage) ; à suivre si un compte rendu automatique en texte était ajouté.
- Hébergement de données de santé (HDS) : condition pour passer le service dans le cloud.
- Quotas GPU gratuits de Kaggle : ils conditionnent le plafond d'entraînements (`configs/service.yaml`).

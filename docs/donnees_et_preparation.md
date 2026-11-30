# Données et préparation — rapport

## Le jeu de données

Collection publique **ADHD-200** : IRM cérébrales de 8 hôpitaux, avec diagnostic (témoin ou TDAH).
Un vrai problème de terrain : peu d'images pour un réseau 3D, des appareils et des populations très différents d'un hôpital à l'autre.

| Étape | Nombre | Raison |
| --- | --- | --- |
| Fichiers reçus | 1 254 | — |
| IRM d'activité (hors sujet) | − 293 | Le projet ne traite que les IRM anatomiques |
| Image mise en quarantaine | − 1 | OHSU, dimensions atypiques : gardée telle quelle, non réparée |
| Patients retenus | 960 | dont 934 avec diagnostic (575 témoins, 359 TDAH) |
| Sans diagnostic exploitable | 26 | Brown : réservés aux arrivées simulées |

## Nettoyage et préparation

| Problème | Traitement |
| --- | --- |
| Valeurs manquantes | Diagnostic absent : patient exclu de l'apprentissage (jamais deviné) |
| Valeurs extrêmes | Intensités coupées aux 1er et 99e centiles, puis ramenées entre 0 et 1 |
| Formats différents | Même orientation, voxels de 1 mm, bords vides retirés, cube de 128³ (recette unique, `configs/pipeline.yaml`) |
| Classes déséquilibrées | Classe TDAH pondérée dans la fonction d'erreur (336 / 227 ≈ 1,48) |
| Identité des patients | Numéro de dossier remplacé par un code (HMAC, clé hors du dépôt) |
| Fichiers abîmés | Quarantaine avec motif, sans bloquer les autres |

Les variables sont apprises par le réseau 3D à partir de l'image ; quatre mesures simples (luminosité, contraste,
zones claires, place occupée) servent à surveiller la dérive.

## Répartition, par patient (jamais deux groupes pour un même patient)

| Groupe | Patients | Rôle |
| --- | --- | --- |
| Entraînement | 563 | Apprendre |
| Validation | 119 | Choisir le modèle |
| Test interne | 119 | Noter (dont 40 servent de nouveaux patients diagnostiqués pour la démonstration du réentraînement) |
| Test externe (NeuroIMAGE) | 73 | Noter sur un hôpital jamais vu |
| Témoins externes (WashU) | 60 | Mesurer les fausses alertes |

## Entraînement et choix de l'algorithme

Réseaux de neurones à convolutions **3D** (PyTorch), car l'information est dans le volume entier du cerveau.
Deux architectures compactes (SimpleCNN3D, ResNet3D) × deux vitesses d'apprentissage : 4 essais comparés
sur la validation, avec arrêt anticipé et réduction de la vitesse quand la validation stagne
(`configs/training.yaml`, `adhd/train.py`). Choix : ResNet3D, AUC de validation 0,704.
Résultats détaillés et limites : [fiche du modèle](model_card.md).

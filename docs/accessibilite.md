# Accessibilité

Les utilisateurs sont des chercheurs et des techniciens, y compris des personnes en situation de handicap.
Ce qui est en place, et ce qu'il resterait à faire avant un usage réel.

## En place

| Besoin | Réponse | Où |
| --- | --- | --- |
| Vision des couleurs (daltonisme) | Un état n'est jamais signalé par la couleur seule : chaque message porte une icône et un mot (« Alerte : », « OK : ») | `adhd/dashboard.py` (`alerte`, `ok`) |
| Lecteur d'écran | Tableaux en vrais tableaux (en-têtes de colonnes) ; chaque carte de sensibilité a un titre sous l'image (« Vue de côté », « Vue de face », « Vue de dessus ») ; la légende décrit les zones par leur clarté, pas seulement par leur couleur | Tableau de bord |
| Navigation au clavier | Onglets, boutons et listes de Streamlit utilisables au clavier (Tab, Entrée, flèches) | Tableau de bord |
| Langue simple | Libellés en français, sans jargon ; chaque nombre a son unité | Tableau de bord |
| Accès sans interface graphique | Toutes les informations sont aussi disponibles par l'API (JSON), utilisable avec ses propres outils d'assistance | `docs/api.md` |

## À faire avant un usage réel

- Audit selon le **RGAA** (référentiel français d'accessibilité), par une personne formée.
- Test avec un lecteur d'écran (NVDA) et en navigation au clavier seule.
- Contraste vérifié pour toutes les couleurs du tableau de bord.

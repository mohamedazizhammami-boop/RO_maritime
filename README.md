# Optimisation de la navigation d'une croisière

Tableau de bord d'un projet de recherche opérationnelle : à quelle vitesse et par quelle route naviguer pour consommer moins, sans manquer les escales.
Cas étudié : sept nuits en Méditerranée avec le MSC Fantasia, départ de Gênes. Projet académique, sans lien avec MSC.

- **Données** : graphe Neo4j (navire, ports, horaires, étapes, règlements, 103 météos ERA5), lu par `graphe.py`. Fichiers CSV en secours.
- **Modèle et résolution** : `maritime_core.py`, avec SciPy et OR-Tools.
- **Affichage** : Streamlit, `streamlit_app.py` en ligne et `app.py` sur un ordinateur.

Les identifiants de la base ne sont pas dans ce dépôt.

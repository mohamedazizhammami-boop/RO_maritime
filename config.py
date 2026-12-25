"""config.py : SOURCE UNIQUE de la configuration, partagee par le notebook, app.py et les tests.

Les parametres du modele sont dans maritime_core.DEFAULT_PARAMS ; on les expose ici sous le nom PARAMS.
Chaque valeur marquee HYPOTHESE n'est pas une mesure : elle est testee en sensibilite (voir RAPPORT.md).
La source de CHAQUE parametre (URL, citation, fiabilite) est dans SOURCES.md / sources_registry.csv ; un test verifie que tous les parametres y figurent.
Aucun mot de passe ici : NEO4J_PASSWORD est lu dans l'environnement.
"""
import os
try:                                   # python-dotenv est optionnel : sans lui, seules les variables d'environnement sont lues
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from maritime_core import DEFAULT_PARAMS, DEFAULT_SCENARIO_PROBS

SHIP_ID = DEFAULT_PARAMS["ship_id"]
ROUTE_ID = DEFAULT_PARAMS["route_id"]

# dossier -> libelle (meteo reelle ERA5-Ocean via Open-Meteo, collectee par collect_weather.py)
SCENARIOS = {
    "data_ete": "Ete calme (depart 12 juil. 2025)",
    "data_moderee": "Moderee (depart 30 sept. 2025)",
    "data_tempete": "Tempete (depart 11 fev. 2026)",
}
DEFAULT_SCENARIO = "data_moderee"
SCENARIO_PROBS = dict(DEFAULT_SCENARIO_PROBS)      # HYPOTHESE : probabilites des 3 scenarios (optimisation robuste)

PARAMS = dict(DEFAULT_PARAMS)

# Configuration Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"      # Neo4j Aura ecrit NEO4J_USERNAME
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE") or None      # vide : la base par defaut du serveur
# Mode public (streamlit_app.py) : base partagee par plusieurs visiteurs, donc aucune ecriture durable depuis le tableau de bord.
MODE_PUBLIC = os.getenv("MODE_PUBLIC", "").strip().lower() in ("1", "true", "oui")
# Mode Neo4j actif seulement si un mot de passe est configure (fichier .env) ; sinon tout fonctionne en pandas, sans base.
# Le notebook et le tableau de bord chargent la croisiere sans rien effacer dans la base.
USE_NEO4J = bool(NEO4J_PASSWORD)

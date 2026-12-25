"""maintien_base.py : une petite ecriture dans Neo4j, pour qu'une base Aura gratuite ne se mette pas en pause.

Neo4j Aura met en pause une base gratuite apres 3 jours sans ECRITURE ; les lectures ne comptent pas :
https://support.neo4j.com/s/article/16094506528787-Support-resources-and-FAQ-for-Aura-Free-Tier
Lance deux fois par jour par GitHub Actions (.github/workflows/maintien_base.yml), et a chaque relecture par le tableau de bord en ligne.
Seule la date `derniere_activite` de la croisiere change : aucun calcul ne la lit.
"""
import os
import sys


def signe_de_vie(driver, database=None):
    """Date la croisiere. Rend False si elle n'est pas dans la base."""
    r = driver.execute_query("MATCH (r:Route) SET r.derniere_activite = datetime() RETURN count(r) AS n", **({"database_": database} if database else {}))
    return r.records[0]["n"] > 0


def main():
    from neo4j import GraphDatabase
    uri, pwd = (os.getenv(k, "").strip() for k in ("NEO4J_URI", "NEO4J_PASSWORD"))
    user = os.getenv("NEO4J_USERNAME", "").strip() or "neo4j"
    if not uri or not pwd:
        sys.exit("Il manque NEO4J_URI ou NEO4J_PASSWORD dans les secrets du depot (Settings, Secrets and variables, Actions).")
    try:
        with GraphDatabase.driver(uri, auth=(user, pwd), connection_timeout=20) as d:
            ok = signe_de_vie(d, os.getenv("NEO4J_DATABASE", "").strip() or None)
    except Exception as e:
        sys.exit(f"Neo4j n'a pas repondu ({type(e).__name__}). Ouvrez https://console.neo4j.io : si l'instance est en pause, relancez-la. Sinon, verifiez les secrets.")
    if not ok:
        sys.exit("La base repond mais ne contient pas la croisiere. Ouvrez une fois le tableau de bord en ligne : il la charge tout seul.")
    print("Base active, date mise a jour.")


if __name__ == "__main__":
    main()

"""neo4j_results.py : ecrit les PLANS calcules (reference et optimise, 3 scenarios meteo) dans le graphe Neo4j.

Modele ajoute au graphe de connaissances :
    (:Plan {id, scenario, label, fuel_t, co2_t, cost_eur, objective_eur, discomfort, late_h, duration_h, gain_fuel_pct})
        -[:FOR_ROUTE]->(:Route)
        -[:UNDER]->(:WeatherScenario)
        -[:USES {leg_no, variant, time_h, arrival_h, late_h, v_sog_kn, v_water_kn, hs_m, fuel_t, co2_t, cost_eur, discomfort}]->(:Leg)

Usage (depuis le dossier du projet, base deja chargee par le notebook) :
    python neo4j_results.py
Ne vide PAS le graphe : seuls les 6 plans de reference et optimises sont remplaces. Si la croisiere n'y est pas, elle est chargee d'abord (sans rien effacer).
Le tableau de bord ecrit ces plans tout seul quand il charge la croisiere.
"""
import getpass
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import config as cfg
from graphe import MERS, GrapheIncomplet, charger_projet, lire_graphe
from maritime_core import _rows

USES_COLS = ["leg_no", "variant", "time_h", "arrival_h", "late_h", "v_sog_kn", "v_water_kn", "hs_m", "fuel_t", "co2_t", "cost_eur", "discomfort"]
SUMMARY_KEYS = ["fuel_t", "co2_t", "cost_eur", "objective_eur", "discomfort", "late_h", "duration_h"]


def plan_payload(scenario, label, metrics, df, ref_fuel_t):
    """Prepare (sans toucher a la base) les proprietes du noeud Plan et des relations USES."""
    props = {k: round(float(metrics[k]), 3) for k in SUMMARY_KEYS if k in metrics}
    props.update(scenario=scenario, label=label, gain_fuel_pct=float(round((1 - float(metrics["fuel_t"]) / float(ref_fuel_t)) * 100, 3)))
    d = df[["leg_id"] + USES_COLS].copy()
    num = [c for c in USES_COLS if c not in ("leg_no", "variant")]
    d[num] = d[num].astype(float).round(3)
    rows = [{"leg_id": r["leg_id"], "props": {k: v for k, v in r.items() if k != "leg_id"}} for r in _rows(d)]
    return f"{scenario}|{label}", props, rows


def save_plan(driver, plan_id, props, rows, route_id, database=None):
    kw = {"database_": database} if database else {}
    driver.execute_query(
        "MERGE (pl:Plan {id: $id}) SET pl += $props "
        "WITH pl MATCH (rt:Route {id: $route}) MERGE (pl)-[:FOR_ROUTE]->(rt) "
        "WITH pl OPTIONAL MATCH (m:WeatherScenario {id: $scenario}) FOREACH (x IN CASE WHEN m IS NULL THEN [] ELSE [m] END | MERGE (pl)-[:UNDER]->(x)) "
        "WITH pl UNWIND $rows AS row MATCH (l:Leg {id: row.leg_id}) MERGE (pl)-[u:USES]->(l) SET u += row.props",
        parameters_={"id": plan_id, "props": props, "route": route_id, "scenario": props["scenario"], "rows": rows}, **kw)


def main():
    from neo4j import GraphDatabase
    pwd = cfg.NEO4J_PASSWORD or getpass.getpass("Mot de passe Neo4j : ")
    driver = GraphDatabase.driver(cfg.NEO4J_URI, auth=(cfg.NEO4J_USER, pwd), notifications_min_severity="OFF")
    driver.verify_connectivity()
    db = cfg.NEO4J_DATABASE
    try:
        data = lire_graphe(driver, cfg.PARAMS, db)
    except GrapheIncomplet as e:
        print("Croisiere absente ou incomplete dans la base :", e, "- chargement (rien n'est efface)")
        data = charger_projet(driver, ROOT, cfg.PARAMS, db)
    for r in ecrire_plans(driver, data, db):
        print(r)
    print("Plans ecrits dans le graphe. Voir neo4j_requetes.cypher (section Resultats).")
    driver.close()


def ecrire_plans(driver, data, db=None):
    """Optimise les 3 mers types avec les donnees LUES DANS LE GRAPHE et ecrit reference et optimum. Rend une ligne de texte par plan."""
    kw = {"database_": db} if db else {}
    out = []
    driver.execute_query("CREATE CONSTRAINT plan_id IF NOT EXISTS FOR (p:Plan) REQUIRE p.id IS UNIQUE", **kw)
    driver.execute_query("MATCH (pl:Plan) WHERE pl.label IN ['reference', 'optimise'] DETACH DELETE pl", **kw)
    for sc in MERS:
        P = data.probleme(sc, cfg.PARAMS)
        _, _, base, df_ref = P.baseline()
        _, _, opt, df_opt = P.solve_enumerate()
        for label, m, df in (("reference", base, df_ref), ("optimise", opt, df_opt)):
            pid, props, rows = plan_payload(sc, label, m, df, float(base["fuel_t"]))
            save_plan(driver, pid, props, rows, cfg.PARAMS["route_id"], db)
            out.append(f"  plan {pid} : {props['fuel_t']} t, gain {props['gain_fuel_pct']} %")
    return out


if __name__ == "__main__":
    main()

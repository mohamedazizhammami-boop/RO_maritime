"""maritime_core.py : coeur du projet (graphe Neo4j + optimisation).

Fichier SOURCE UNIQUE du moteur : le notebook, le tableau de bord (app.py) et les tests l'importent.
Il n'est plus reecrit par le notebook.  Les parametres par defaut sont dans DEFAULT_PARAMS ; config.py les expose.
Unites dans les noms de colonnes : _m, _kn, _nm, _h, _t, _eur.

Modele (resume, voir RAPPORT.md) pour chaque etape i, variante k et duree t_i :
    v_sog = d/t ; v_eau = v_sog + delta*Hs ; carburant = kappa*v_eau^n*t + hotel*t (n = speed_exponent, 3 par defaut)
    cout = carburant*prix(ECA) + prix_EUA * part_ETS(etape) * CO2 (voir config / RAPPORT.md pour la source de chaque valeur)
    inconfort = t*max(0, Hs - seuil)^2 ; retard penalise a CHAQUE escale et a l'arrivee finale, avec un plafond dur
"""
import itertools
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

DATA_DIR = "data_moderee"
FILES = ["ship", "ports", "itinerary", "legs", "weather_zones",
         "regulatory_zones", "regulations", "leg_zones"]
TOL_H = 1e-3          # tolerance numerique (heures, ~3,6 s) pour valider une solution

# ----------------------------------------------------------------------------
# PARAMETRES (source unique ; HYPOTHESE = choix de modelisation a justifier, pas une donnee mesuree)
# ----------------------------------------------------------------------------
DEFAULT_PARAMS = dict(
    ship_id="SHIP1",
    route_id="ROUTE1",
    draft_margin_m=0.0,           # 0 : max_draft_m des ports = tirant d'eau maximal AUTORISE publie (marge deja incluse)
    price_hfo_eur_t=534.0,        # SOURCE : HSFO Malte 580 USD/t (Oilmonster, 10/12/2026) / 1,0855 (BCE) ; utilisable seulement avec epurateur (sensibilite)
    price_mgo_eur_t=999.0,        # SOURCE : LSMGO 0,1 % Malte 1 084 USD/t (Oilmonster, 10/12/2026 ; ENGINE 9/12 : 1 043-1 060) / 1,0855 (BCE)
    co2_factor_hfo=3.114,         # SOURCE : OMI MEPC.364(79) (t CO2 / t fuel lourd)
    co2_factor_mgo=3.206,         # SOURCE : OMI MEPC.364(79) (t CO2 / t gazole marin)
    co2_price_eur_t=83.37,        # SOURCE : quota EU ETS, enchere spot du 8/12/2026 (Reuters) ; applique x ets_share de chaque etape
    speed_exponent=3.0,           # SOURCE : regle cubique (OMI Green Voyage 2050) ; 3,1-3,5 mesure sur porte-conteneurs (Boren 2023) : sensibilite
    hotel_share=None,             # None = repartition du CSV (101/43 t/j, soit 30 % hotel : HYPOTHESE) ; sinon part hotel du total 144 t/j (litterature : 25-38 %)
    delta_hs_kn_per_m=0.5,        # HYPOTHESE : perte de vitesse (noeuds) par metre de Hs ; aucune source ne la fixe (voir RAPPORT 7)
    hs_comfort_threshold_m=2.0,   # HYPOTHESE : seuil de confort passagers (Hs, m)
    comfort_weight_eur=300.0,     # HYPOTHESE : EUR par unite d'inconfort (m2.h)
    late_penalty_eur_h=5000.0,    # HYPOTHESE : penalite par heure de retard A L'ARRIVEE FINALE
    late_penalty_stop_eur_h=5000.0,  # HYPOTHESE : penalite par heure de retard a CHAQUE escale intermediaire (temps perdu a terre) ; 0 = retards gratuits
    v_min_sog_kn=8.0,             # HYPOTHESE : vitesse sol minimale acceptable
    max_late_h=6.0,               # HYPOTHESE : retard maximal tolere a CHAQUE escale (plafond dur), heures
    baseline_mode="auto",         # "schedule" | "service_speed" | "auto" (schedule si planned_*_h existent)
    wave_direction=False,         # False : toute vague freine comme une vague de face (prudent) ; True : perte x facteur de direction (Kwon 2008)
    hs_mode="max",                # "max" : Hs maximal des points de l'etape (conservateur) ; "mean" : Hs moyen
)

# Hypotheses de scenarios probabilises (optimisation robuste) : a justifier / faire varier
DEFAULT_SCENARIO_PROBS = {"data_ete": 0.3, "data_moderee": 0.5, "data_tempete": 0.2}


# ----------------------------------------------------------------------------
# 1. CHARGEMENT ET CONTROLE DES DONNEES
# ----------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    """Charge les 8 fichiers CSV d'un dossier de scenario."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dossier de scenario introuvable : {data_dir!r}")
    return {n: pd.read_csv(os.path.join(data_dir, f"{n}.csv")) for n in FILES}


_FLAGS = ("FICTIF", "A CONFIRMER", "À CONFIRMER", "APPROXIMATIV", "CONFLIT", "NON VERIFIEE", "NON VÉRIFIÉE", "HYPOTHÈSE", "HYPOTHESE")


def great_circle_nm(lat1, lon1, lat2, lon2):
    """Distance orthodromique (milles marins) : plancher physique de toute distance maritime."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 3440.065 * math.asin(math.sqrt(a))


def check_data(d, params=None):
    """Controles de coherence. Retourne (erreurs, avertissements).

    Erreurs  : le calcul serait faux ou impossible.  Avertissements : donnees a confirmer / hypotheses.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    errors, warns = [], []
    ship = d["ship"].set_index("id")
    if p["ship_id"] not in ship.index:
        errors.append(f"Navire {p['ship_id']} absent de ship.csv")
    ports = set(d["ports"]["locode"])
    for _, r in d["itinerary"].iterrows():
        if r.locode not in ports:
            errors.append(f"Escale {r.locode} absente de ports.csv")
    for _, r in d["legs"].iterrows():
        for c in ("from_port", "to_port"):
            if r[c] not in ports:
                errors.append(f"Etape {r.leg_id} : port {r[c]} absent de ports.csv")
    itin = d["itinerary"].sort_values("stop_no")
    codes = itin["locode"].tolist()
    for _, r in d["legs"].iterrows():
        i = int(r.leg_no)
        if i < len(codes) and (r.from_port != codes[i - 1] or r.to_port != codes[i]):
            errors.append(f"Etape {r.leg_id} ne correspond pas a l'itineraire ({codes[i-1]} -> {codes[i]})")
    wz, rz = set(d["weather_zones"]["zone_id"]), set(d["regulatory_zones"]["zone_id"])
    for _, r in d["leg_zones"].iterrows():
        ok = (r.zone_id in wz) if r.zone_kind == "weather" else (r.zone_id in rz)
        if not ok:
            errors.append(f"leg_zones : zone {r.zone_id} ({r.zone_kind}) inconnue")
    for _, r in d["regulations"].iterrows():
        if r.zone_id not in rz:
            errors.append(f"Reglement {r.reg_id} : zone {r.zone_id} absente de regulatory_zones.csv")
    wz_legs = set(d["leg_zones"].loc[d["leg_zones"].zone_kind == "weather", "leg_id"])
    for lid in d["legs"]["leg_id"]:
        if lid not in wz_legs:
            errors.append(f"Etape {lid} sans zone meteo : lancez collect_weather.py (sinon Hs = 0, mer faussement calme)")
    fr = d["leg_zones"].groupby(["leg_id", "zone_kind"])["fraction"].sum()
    for (lid, kind), v in fr.items():
        if v > 1.0 + 1e-9 and kind == "regulatory":
            warns.append(f"leg_zones : fractions reglementaires > 1 sur {lid} (somme {v:.2f}) : verifier si les zones se recouvrent")
    if (d["legs"]["distance_nm"] <= 0).any():
        errors.append("Distance <= 0 dans legs.csv")
    if p["ship_id"] in ship.index:
        s = ship.loc[p["ship_id"]]
        if not (s.v_min_kn < s.v_service_kn <= s.v_max_kn):
            errors.append("Vitesses du navire incoherentes (v_min < v_service <= v_max)")
        # compatibilite navire / ports d'escale
        for _, r in itin.iterrows():
            pr = d["ports"].set_index("locode").loc[r.locode]
            if pr.max_loa_m < s.loa_m:
                errors.append(f"Escale {r.locode} : longueur max {pr.max_loa_m} m < navire {s.loa_m} m")
            if pr.max_draft_m < s.draft_m + p["draft_margin_m"]:
                errors.append(f"Escale {r.locode} : tirant d'eau max {pr.max_draft_m} m < navire {s.draft_m} m + marge")
        # vitesse requise par l'horaire publie vs capacite du navire
        if {"planned_departure_h", "planned_arrival_h"} <= set(itin.columns):
            for _, l in d["legs"][d["legs"].variant == "direct"].iterrows():
                i = int(l.leg_no)
                dur = itin.planned_arrival_h.iloc[i] - itin.planned_departure_h.iloc[i - 1]
                if dur <= 0:
                    errors.append(f"Horaire publie incoherent sur {l.leg_id} (duree <= 0)")
                elif l.distance_nm / dur > s.v_max_kn:
                    warns.append(f"{l.leg_id} : l'horaire publie demande {l.distance_nm/dur:.1f} kn > vitesse max du navire ({s.v_max_kn} kn)")
    # distance maritime >= distance orthodromique entre les ports (sinon la distance est impossible)
    pt = d["ports"].set_index("locode")
    for _, l in d["legs"].iterrows():
        if l.from_port in pt.index and l.to_port in pt.index:
            gc = great_circle_nm(pt.loc[l.from_port, "lat"], pt.loc[l.from_port, "lon"], pt.loc[l.to_port, "lat"], pt.loc[l.to_port, "lon"])
            if l.distance_nm < 0.98 * gc:
                errors.append(f"{l.leg_id} : distance {l.distance_nm} NM inferieure a la distance orthodromique {gc:.0f} NM")
    if "ets_share" in d["legs"].columns and not d["legs"]["ets_share"].between(0, 1).all():
        errors.append("legs.csv : ets_share doit etre dans [0, 1]")
    for n in FILES:                                         # tracabilite : aucune ligne sans source
        if "source" in d[n].columns:
            vide = d[n]["source"].isna() | (d[n]["source"].astype(str).str.strip() == "")
            if vide.any():
                errors.append(f"{n}.csv : {int(vide.sum())} ligne(s) sans source")
    # fenetres horaires coherentes
    for _, r in itin.iterrows():
        if pd.notna(r.earliest_arrival_h) and pd.notna(r.latest_arrival_h) and r.earliest_arrival_h > r.latest_arrival_h:
            errors.append(f"Fenetre horaire vide a l'escale {r.locode}")
    # donnees fictives / a confirmer / hypotheses
    for n in FILES:
        if "source" in d[n].columns:
            s_ = d[n]["source"].astype(str).str.upper()
            fic = s_.str.contains("FICTIF").sum()
            if fic:
                warns.append(f"{n}.csv : {fic}/{len(d[n])} ligne(s) FICTIVE(S)")
            conf = s_.str.contains("CONFIRMER|APPROXIMATIV|CONFLIT|NON V.RIFI.E|HYPOTH.SE", regex=True).sum()
            if conf:
                warns.append(f"{n}.csv : {conf}/{len(d[n])} ligne(s) a confirmer / approximatives / hypotheses")
    return errors, warns


# ----------------------------------------------------------------------------
# 2. REQUÊTES CYPHER (Neo4j) ET ÉQUIVALENTS PANDAS (mode sans base)
# ----------------------------------------------------------------------------
CYPHER_SCHEMA = [
    "CREATE CONSTRAINT ship_id IF NOT EXISTS FOR (s:Ship) REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT port_id IF NOT EXISTS FOR (p:Port) REQUIRE p.locode IS UNIQUE",
    "CREATE CONSTRAINT route_id IF NOT EXISTS FOR (r:Route) REQUIRE r.id IS UNIQUE",
    "CREATE CONSTRAINT leg_id IF NOT EXISTS FOR (l:Leg) REQUIRE l.id IS UNIQUE",
    "CREATE CONSTRAINT wz_id IF NOT EXISTS FOR (w:WeatherZone) REQUIRE w.id IS UNIQUE",
    "CREATE CONSTRAINT rz_id IF NOT EXISTS FOR (z:RegulatoryZone) REQUIRE z.id IS UNIQUE",
    "CREATE CONSTRAINT reg_id IF NOT EXISTS FOR (r:Regulation) REQUIRE r.id IS UNIQUE",
]

CYPHER_PORTS = """
MATCH (s:Ship {id: $ship})
MATCH (p:Port)
RETURN p.locode AS locode, p.name AS name, p.max_loa_m AS max_loa_m, p.max_draft_m AS max_draft_m,
       (p.max_loa_m >= s.loa_m AND p.max_draft_m >= s.draft_m + $margin) AS compatible
ORDER BY locode
"""

CYPHER_LEGS = """
MATCH (rt:Route {id: $route})-[:HAS_LEG]->(l:Leg)
MATCH (l)-[:DEPARTS_FROM]->(pd:Port)
MATCH (l)-[:ARRIVES_AT]->(pa:Port)
OPTIONAL MATCH (l)-[:CROSSES]->(w:WeatherZone)
WITH l, pd, pa, coalesce(max(w.hs_m), 0.0) AS hs_m, coalesce(max(w.hs_mean_m), max(w.hs_m), 0.0) AS hs_mean_m
OPTIONAL MATCH (l)-[cz:CROSSES]->(:RegulatoryZone)<-[:APPLIES_TO]-(r:Regulation)<-[:SUBJECT_TO]-(:Ship {id: $ship})
RETURN l.id AS leg_id, l.leg_no AS leg_no, l.variant AS variant, l.distance_nm AS distance_nm, l.ets_share AS ets_share,
       pd.locode AS from_port, pa.locode AS to_port, hs_m, hs_mean_m,
       min(CASE WHEN r.type = 'SPEED' THEN r.speed_limit_kn END) AS speed_limit_kn,
       sum(CASE WHEN r.type = 'SPEED' THEN cz.fraction ELSE 0.0 END) AS speed_fraction,
       sum(CASE WHEN r.type = 'ECA' THEN cz.fraction ELSE 0.0 END) AS eca_fraction
ORDER BY leg_no, variant
"""

# Memes contraintes, pour une meteo donnee ($scenario) ou pour toutes ($scenario = null) : voir graphe.py
CYPHER_LEGS_METEO = """
MATCH (m:WeatherScenario) WHERE $scenario IS NULL OR m.id = $scenario
MATCH (:Route {id: $route})-[:HAS_LEG]->(l:Leg)-[:CROSSES]->(:WeatherZone)<-[o:OBSERVED]-(m)
MATCH (l)-[:DEPARTS_FROM]->(pd:Port)
MATCH (l)-[:ARRIVES_AT]->(pa:Port)
WITH m, l, pd, pa, max(o.hs_m) AS hs_m, max(o.hs_mean_m) AS hs_mean_m, max(o.dir_factor) AS dir_factor, max(o.waves_from_deg) AS waves_from_deg
OPTIONAL MATCH (l)-[cz:CROSSES]->(:RegulatoryZone)<-[:APPLIES_TO]-(r:Regulation)<-[:SUBJECT_TO]-(:Ship {id: $ship})
RETURN m.id AS scenario, l.id AS leg_id, l.leg_no AS leg_no, l.variant AS variant, l.distance_nm AS distance_nm, l.ets_share AS ets_share,
       pd.locode AS from_port, pa.locode AS to_port, hs_m, hs_mean_m, dir_factor, waves_from_deg,
       min(CASE WHEN r.type = 'SPEED' THEN r.speed_limit_kn END) AS speed_limit_kn,
       sum(CASE WHEN r.type = 'SPEED' THEN cz.fraction ELSE 0.0 END) AS speed_fraction,
       sum(CASE WHEN r.type = 'ECA' THEN cz.fraction ELSE 0.0 END) AS eca_fraction
ORDER BY scenario, leg_no, variant
"""

CYPHER_ITIN = """
MATCH (rt:Route {id: $route})-[c:CALLS_AT]->(p:Port)
RETURN c.stop_no AS stop_no, p.locode AS locode, p.name AS name, c.stay_h AS stay_h,
       c.earliest_arrival_h AS earliest_arrival_h, c.latest_arrival_h AS latest_arrival_h,
       c.planned_arrival_h AS planned_arrival_h, c.planned_departure_h AS planned_departure_h
ORDER BY stop_no
"""

CYPHER_REGS_FOR_LEG = """
MATCH (l:Leg {id: $leg})-[cz:CROSSES]->(z:RegulatoryZone)<-[:APPLIES_TO]-(r:Regulation)<-[:SUBJECT_TO]-(:Ship {id: $ship})
RETURN z.name AS zone, r.name AS regulation, r.type AS type, r.speed_limit_kn AS speed_limit_kn,
       r.max_sulfur_pct AS max_sulfur_pct, cz.fraction AS fraction
"""


def _none(v):
    """Convertit NaN en None (Neo4j n'accepte pas NaN comme valeur absente)."""
    return None if (isinstance(v, float) and math.isnan(v)) else v


def _rows(df):
    return [{k: _none(v) for k, v in r.items()} for r in df.to_dict("records")]


def load_into_neo4j(driver, d, params=None, database=None, wipe=False):
    """Charge les CSV dans Neo4j avec MERGE (rejouable sans créer de doublons)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    kw = {"database_": database} if database else {}

    def run(q, **prm):
        driver.execute_query(q, parameters_=prm, **kw)

    if wipe:
        run("MATCH (n) DETACH DELETE n")
    for q in CYPHER_SCHEMA:
        run(q)
    run("UNWIND $rows AS row MERGE (s:Ship {id: row.id}) SET s += row", rows=_rows(d["ship"]))
    run("UNWIND $rows AS row MERGE (p:Port {locode: row.locode}) SET p += row", rows=_rows(d["ports"]))
    run("UNWIND $rows AS row MERGE (z:WeatherZone {id: row.zone_id}) SET z += row, z.id = row.zone_id",
        rows=_rows(d["weather_zones"]))
    run("UNWIND $rows AS row MERGE (z:RegulatoryZone {id: row.zone_id}) SET z += row, z.id = row.zone_id",
        rows=_rows(d["regulatory_zones"]))
    run("UNWIND $rows AS row MERGE (r:Regulation {id: row.reg_id}) SET r += row, r.id = row.reg_id "
        "WITH r, row MATCH (z:RegulatoryZone {id: row.zone_id}) MERGE (r)-[:APPLIES_TO]->(z)",
        rows=_rows(d["regulations"]))
    run("MERGE (rt:Route {id: $route}) WITH rt MATCH (s:Ship {id: $ship}) MERGE (rt)-[:FOR_SHIP]->(s)",
        route=p["route_id"], ship=p["ship_id"])
    run("UNWIND $rows AS row MATCH (rt:Route {id: $route}) MATCH (pt:Port {locode: row.locode}) "
        "MERGE (rt)-[c:CALLS_AT {stop_no: row.stop_no}]->(pt) "
        "SET c.stay_h = row.stay_h, c.earliest_arrival_h = row.earliest_arrival_h, "
        "c.latest_arrival_h = row.latest_arrival_h, c.planned_arrival_h = row.planned_arrival_h, "
        "c.planned_departure_h = row.planned_departure_h",
        rows=_rows(d["itinerary"]), route=p["route_id"])
    run("UNWIND $rows AS row MATCH (rt:Route {id: $route}) "
        "MERGE (l:Leg {id: row.leg_id}) SET l.leg_no = row.leg_no, l.variant = row.variant, "
        "l.distance_nm = row.distance_nm, l.ets_share = row.ets_share "
        "MERGE (rt)-[:HAS_LEG]->(l) "
        "WITH l, row MATCH (pd:Port {locode: row.from_port}), (pa:Port {locode: row.to_port}) "
        "MERGE (l)-[:DEPARTS_FROM]->(pd) MERGE (l)-[:ARRIVES_AT]->(pa)",
        rows=_rows(d["legs"]), route=p["route_id"])
    run("UNWIND $rows AS row MATCH (l:Leg {id: row.leg_id}), (z:WeatherZone {id: row.zone_id}) "
        "MERGE (l)-[c:CROSSES]->(z) SET c.fraction = row.fraction",
        rows=_rows(d["leg_zones"][d["leg_zones"].zone_kind == "weather"]))
    run("UNWIND $rows AS row MATCH (l:Leg {id: row.leg_id}), (z:RegulatoryZone {id: row.zone_id}) "
        "MERGE (l)-[c:CROSSES]->(z) SET c.fraction = row.fraction",
        rows=_rows(d["leg_zones"][d["leg_zones"].zone_kind == "regulatory"]))
    run("MATCH (s:Ship {id: $ship}), (r:Regulation) WHERE s.gt >= r.min_gt MERGE (s)-[:SUBJECT_TO]->(r)",
        ship=p["ship_id"])


def neo4j_status(driver, params=None, database=None):
    """Verifie la connexion et la presence des donnees du scenario dans Neo4j (a appeler avant d'activer le mode Neo4j)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    kw = {"database_": database} if database else {}
    try:
        driver.verify_connectivity()
        res = driver.execute_query(
            "OPTIONAL MATCH (rt:Route {id: $route}) OPTIONAL MATCH (rt)-[:HAS_LEG]->(l:Leg) "
            "OPTIONAL MATCH (s:Ship {id: $ship}) "
            "RETURN count(DISTINCT rt) AS routes, count(DISTINCT l) AS legs, count(DISTINCT s) AS ships",
            parameters_={"route": p["route_id"], "ship": p["ship_id"]}, **kw)
        r = res.records[0].data()
    except Exception as e:  # connexion, authentification, base absente...
        return dict(ok=False, error=f"{type(e).__name__}: {e}")
    return dict(ok=bool(r["routes"] and r["legs"] and r["ships"]), **r)


class Backend:
    """Exécute les 'requêtes' soit dans Neo4j (use_neo4j=True), soit en pandas (mode sans base)."""

    def __init__(self, d, params=None, driver=None, database=None):
        self.d = d
        self.p = {**DEFAULT_PARAMS, **(params or {})}
        self.driver = driver
        self.database = database
        if driver is not None:
            st = neo4j_status(driver, self.p, database)
            if not st["ok"]:
                raise RuntimeError(
                    f"Neo4j : base vide ou incomplete ({st}). Chargez d'abord les CSV avec "
                    "load_into_neo4j(driver, data, PARAMS), ou depuis le tableau de bord (page Graphe Neo4j).")

    def _cypher(self, q, **prm):
        kw = {"database_": self.database} if self.database else {}
        res = self.driver.execute_query(q, parameters_=prm, **kw)
        return pd.DataFrame([r.data() for r in res.records])

    # -- Q1 : ports compatibles
    def compatible_ports(self):
        if self.driver:
            return self._cypher(CYPHER_PORTS, ship=self.p["ship_id"], margin=self.p["draft_margin_m"])
        s = self.d["ship"].set_index("id").loc[self.p["ship_id"]]
        pt = self.d["ports"].copy()
        pt["compatible"] = (pt.max_loa_m >= s.loa_m) & (pt.max_draft_m >= s.draft_m + self.p["draft_margin_m"])
        return pt[["locode", "name", "max_loa_m", "max_draft_m", "compatible"]].sort_values("locode").reset_index(drop=True)

    # -- Q2 : contraintes par étape/variante
    def leg_constraints(self):
        if self.driver:
            df = self._cypher(CYPHER_LEGS, route=self.p["route_id"], ship=self.p["ship_id"])
            for c in ("speed_limit_kn",):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            # la part ETS est stockee sur les noeuds Leg ; si le graphe a ete charge par une version anterieure
            # (sans cette propriete), on la relit dans les CSV
            if ("ets_share" not in df.columns or df["ets_share"].isna().all()) and "ets_share" in self.d["legs"].columns:
                df = df.drop(columns=["ets_share"], errors="ignore").merge(self.d["legs"][["leg_id", "ets_share"]], on="leg_id", how="left")
            return df
        d = self.d
        s = d["ship"].set_index("id").loc[self.p["ship_id"]]
        regs = d["regulations"][d["regulations"].min_gt <= s["gt"]]
        wz = d["weather_zones"].set_index("zone_id")
        rows = []
        for _, l in d["legs"].iterrows():
            lz = d["leg_zones"][d["leg_zones"].leg_id == l.leg_id]
            w = lz[lz.zone_kind == "weather"]
            hs = max([float(wz.loc[z, "hs_m"]) for z in w.zone_id], default=0.0)
            hs_mean = max([float(wz.loc[z, "hs_mean_m"]) if pd.notna(wz.loc[z, "hs_mean_m"]) else float(wz.loc[z, "hs_m"])
                           for z in w.zone_id], default=0.0)
            r = lz[lz.zone_kind == "regulatory"].merge(regs, on="zone_id")
            sp = r[r.type == "SPEED"]
            rows.append(dict(
                leg_id=l.leg_id, leg_no=int(l.leg_no), variant=l.variant, distance_nm=float(l.distance_nm),
                from_port=l.from_port, to_port=l.to_port, hs_m=hs, hs_mean_m=hs_mean,
                speed_limit_kn=float(sp.speed_limit_kn.min()) if len(sp) else float("nan"),
                speed_fraction=float(sp.fraction.sum()),
                eca_fraction=float(r.loc[r.type == "ECA", "fraction"].sum()),
                ets_share=float(l["ets_share"]) if "ets_share" in l.index and pd.notna(l["ets_share"]) else 1.0,
            ))
        return pd.DataFrame(rows).sort_values(["leg_no", "variant"]).reset_index(drop=True)

    # -- Q3 : itinéraire
    def itinerary(self):
        if self.driver:
            return self._cypher(CYPHER_ITIN, route=self.p["route_id"])
        return self.d["itinerary"].sort_values("stop_no").reset_index(drop=True)

    # -- Q4 : règles applicables à une étape
    def regulations_for_leg(self, leg_id):
        if self.driver:
            return self._cypher(CYPHER_REGS_FOR_LEG, leg=leg_id, ship=self.p["ship_id"])
        d = self.d
        s = d["ship"].set_index("id").loc[self.p["ship_id"]]
        regs = d["regulations"][d["regulations"].min_gt <= s["gt"]]
        rz = d["regulatory_zones"].rename(columns={"name": "zone"})[["zone_id", "zone"]]
        lz = d["leg_zones"][(d["leg_zones"].leg_id == leg_id) & (d["leg_zones"].zone_kind == "regulatory")]
        r = lz.merge(regs, on="zone_id").merge(rz, on="zone_id").rename(columns={"name": "regulation"})
        return r[["zone", "regulation", "type", "speed_limit_kn", "max_sulfur_pct", "fraction"]].reset_index(drop=True)




# ----------------------------------------------------------------------------
# 3. UTILITAIRES SUR LES DONNEES (meteo, fenetres horaires)
# ----------------------------------------------------------------------------

def scale_weather(legs, factor=1.0, factor_by_leg=None):
    """Retourne une copie de `legs` avec Hs multiplie (tous les etapes : factor ; certaines : factor_by_leg={leg_no: f})."""
    out = legs.copy()
    f = pd.Series(float(factor), index=out.index)
    for no, k in (factor_by_leg or {}).items():
        f[out.leg_no == no] = float(k)
    for c in ("hs_m", "hs_mean_m"):
        if c in out.columns:
            out[c] = out[c] * f
    return out


def with_wave_direction(legs, factors):
    """Ajoute dir_factor (1 = vagues de face, 0,14 = de l'arriere) a chaque etape. factors : {leg_id: facteur}, voir data_novembre/."""
    out = legs.assign(dir_factor=legs.leg_id.map(factors))
    if out.dir_factor.isna().any() or not out.dir_factor.between(0, 1).all():
        raise ValueError("facteur de direction manquant ou hors de [0, 1]")
    return out


def with_tolerance(itin, tol_h):
    """Fenetres d'arrivee = horaire publie +/- tol_h, un nombre ou une valeur par escale (necessite planned_arrival_h). Le depart de Genes reste libre."""
    if "planned_arrival_h" not in itin.columns:
        raise ValueError("planned_arrival_h absent de itinerary.csv")
    out = itin.sort_values("stop_no").reset_index(drop=True).copy()
    m = out.stop_no > out.stop_no.min()
    if np.ndim(tol_h):                       # une tolerance par escale, dans l'ordre des arrivees
        tol_h = np.asarray(tol_h, float)
        if len(tol_h) != m.sum():
            raise ValueError(f"{m.sum()} tolerances attendues, {len(tol_h)} recues")
    out.loc[m, "earliest_arrival_h"] = (out.loc[m, "planned_arrival_h"] - tol_h).clip(lower=0.0)
    out.loc[m, "latest_arrival_h"] = out.loc[m, "planned_arrival_h"] + tol_h
    return out


# ----------------------------------------------------------------------------
# 4. MODELE D'OPTIMISATION
# ----------------------------------------------------------------------------
class Problem:
    """Probleme de navigation : pour chaque etape, choisir une variante de route et une duree.

    Modele physique (simplifie ; hypotheses a justifier dans le rapport) :
      - vitesse sol v_sog = d / t ;  vitesse dans l'eau v_w = v_sog + delta * Hs  (perte de vitesse en mer formee)
      - carburant propulsion (t) = kappa * v_w^n * t   (n = speed_exponent, 3 par defaut ; kappa calibre sur la consommation de service)
      - carburant hotelier (t)   = charge_hotel_t_par_h * t
      - cout = carburant * prix (melange HFO/MGO selon la fraction d'etape en zone ECA)
      - inconfort = t * max(0, Hs - seuil)^2
      - retard a l'arrivee j : L_j = max(0, arrivee_j - derniere_arrivee_j) ; L_j <= max_late_h (contrainte dure a chaque escale) ;
        retard penalise a chaque escale intermediaire (late_penalty_stop_eur_h) ET a l'arrivee finale (late_penalty_eur_h).
    Pour des variantes fixees, l'objectif est CONVEXE en t et toutes les contraintes sont LINEAIRES :
    l'optimum local trouve par SciPy est donc l'optimum global du sous-probleme continu.
    """

    def __init__(self, legs, itin, ship_row, params=None):
        self.p = {**DEFAULT_PARAMS, **(params or {})}
        legs = legs.copy().reset_index(drop=True)
        legs["hs_max_m"] = legs["hs_m"]
        if self.p["hs_mode"] == "mean":
            if "hs_mean_m" not in legs.columns:
                raise ValueError("hs_mode='mean' demande la colonne hs_mean_m")
            legs["hs_m"] = legs["hs_mean_m"].fillna(legs["hs_m"])
        elif self.p["hs_mode"] != "max":
            raise ValueError("hs_mode doit valoir 'max' ou 'mean'")
        # hauteur de vagues qui FREINE : Hs, reduite par le facteur de direction si l'option est active (le confort garde Hs entier)
        if self.p["wave_direction"] and "dir_factor" not in legs.columns:
            raise ValueError("wave_direction=True demande la colonne dir_factor (voir with_wave_direction)")
        legs["hs_loss_m"] = legs["hs_m"] * (legs["dir_factor"] if self.p["wave_direction"] else 1.0)
        self.legs = legs
        self.itin = itin.sort_values("stop_no").reset_index(drop=True)
        self.ship = ship_row
        self.n = int(self.legs.leg_no.max())
        self.nexp = float(self.p["speed_exponent"])
        if self.nexp < 1.0:
            raise ValueError("speed_exponent doit etre >= 1 (convexite)")
        if "ets_share" not in self.legs.columns:
            self.legs["ets_share"] = 1.0
        self.legs["ets_share"] = self.legs["ets_share"].fillna(1.0)
        cons_prop, cons_hotel = float(ship_row.cons_service_t_per_day), float(ship_row.hotel_load_t_per_day)
        if self.p.get("hotel_share") is not None:            # repartition propulsion / hotel imposee (total THETIS-MRV conserve)
            tot = cons_prop + cons_hotel
            cons_hotel = tot * float(self.p["hotel_share"]); cons_prop = tot - cons_hotel
        self.kappa = (cons_prop / 24.0) / float(ship_row.v_service_kn) ** self.nexp
        self.hotel_t_h = cons_hotel / 24.0
        self.stay = [float(x) for x in self.itin["stay_h"].fillna(0.0)]
        self.earliest = [float(x) for x in self.itin["earliest_arrival_h"].fillna(0.0)]
        self.latest = [float(x) for x in self.itin["latest_arrival_h"].fillna(1e9)]
        has_plan = {"planned_departure_h", "planned_arrival_h"} <= set(self.itin.columns)
        self.planned_dep = [float(x) for x in self.itin["planned_departure_h"]] if has_plan else None
        self.planned_arr = [float(x) for x in self.itin["planned_arrival_h"]] if has_plan else None
        self.variants = {i: self.legs[self.legs.leg_no == i].reset_index(drop=True) for i in range(1, self.n + 1)}
        self.last_info = {}

    def row(self, i, variant):
        v = self.variants[i]
        return v[v.variant == variant].iloc[0]

    # -- bornes de duree pour une etape/variante
    def bounds(self, row):
        p, s = self.p, self.ship
        vmax_sog = float(s.v_max_kn) - p["delta_hs_kn_per_m"] * row.hs_loss_m
        if vmax_sog <= 0:
            raise ValueError(f"Vitesse max sol <= 0 sur {row.leg_id} : Hs trop elevee pour le modele")
        sf = float(row.speed_fraction) if pd.notna(row.speed_fraction) else 0.0
        if pd.notna(row.speed_limit_kn) and sf > 0:
            tmin = row.distance_nm * (sf / float(row.speed_limit_kn) + (1 - sf) / vmax_sog)
        else:
            tmin = row.distance_nm / vmax_sog
        tmax = row.distance_nm / p["v_min_sog_kn"]
        return tmin, tmax

    # -- metriques d'une etape pour une duree t (heures)
    def leg_metrics(self, row, t):
        p = self.p
        v_w = row.distance_nm / t + p["delta_hs_kn_per_m"] * row.hs_loss_m
        prop = self.kappa * v_w ** self.nexp * t
        hotel = self.hotel_t_h * t
        fuel = prop + hotel
        f = float(row.eca_fraction)
        price = (1 - f) * p["price_hfo_eur_t"] + f * p["price_mgo_eur_t"]
        co2f = (1 - f) * p["co2_factor_hfo"] + f * p["co2_factor_mgo"]
        disc = t * max(0.0, row.hs_m - p["hs_comfort_threshold_m"]) ** 2
        return dict(fuel_t=fuel, prop_fuel_t=prop, hotel_fuel_t=hotel, cost_eur=fuel * price,
                    co2_t=fuel * co2f, discomfort=disc, v_sog_kn=row.distance_nm / t, v_water_kn=v_w)

    def leg_objective(self, row, t):
        m = self.leg_metrics(row, t)
        ets = float(row["ets_share"]) if "ets_share" in row.index and pd.notna(row["ets_share"]) else 1.0
        return m["cost_eur"] + self.p["co2_price_eur_t"] * ets * m["co2_t"] + self.p["comfort_weight_eur"] * m["discomfort"]

    # -- arrivees cumulees : arrivee au stop j+1 = somme des t_k (k<=j) + escales intermediaires (stops 2..j)
    def arrivals(self, t):
        out, acc = [], 0.0
        for j in range(1, self.n + 1):
            acc += t[j - 1]
            if j >= 2:
                acc += self.stay[j - 1]
            out.append(acc)
        return out

    # -- controle de faisabilite d'un plan (a appeler avant d'accepter / exporter une solution)
    def check_plan(self, choice, times, comfort_eps=None, tol=TOL_H):
        """Liste des violations (vide = plan realisable) : variantes, bornes de duree, fenetres horaires, retard max, confort."""
        v = []
        if len(choice) != self.n or len(times) != self.n:
            return [f"plan de longueur {len(choice)}/{len(times)} != {self.n} etapes"]
        for i in range(1, self.n + 1):
            if choice[i - 1] not in set(self.variants[i].variant):
                v.append(f"etape {i} : variante {choice[i-1]!r} inconnue"); continue
            if not np.isfinite(times[i - 1]) or times[i - 1] <= 0:
                v.append(f"etape {i} : duree invalide"); continue
            tmin, tmax = self.bounds(self.row(i, choice[i - 1]))
            if times[i - 1] < tmin - tol:
                v.append(f"etape {i} : duree {times[i-1]:.3f} h < minimum {tmin:.3f} h (vitesse > maximum ou limite reglementaire)")
            if times[i - 1] > tmax + tol:
                v.append(f"etape {i} : duree {times[i-1]:.3f} h > maximum {tmax:.3f} h (vitesse < minimum)")
        if v:
            return v
        arr = self.arrivals(times)
        for j in range(1, self.n + 1):
            if arr[j - 1] < self.earliest[j] - tol:
                v.append(f"escale {j+1} : arrivee {arr[j-1]:.2f} h avant la fenetre ({self.earliest[j]:.2f} h)")
            if arr[j - 1] - self.latest[j] > self.p["max_late_h"] + tol:
                v.append(f"escale {j+1} : retard {arr[j-1]-self.latest[j]:.2f} h > plafond {self.p['max_late_h']} h")
        if comfort_eps is not None:
            disc = sum(self.leg_metrics(self.row(i, choice[i - 1]), times[i - 1])["discomfort"] for i in range(1, self.n + 1))
            if disc > comfort_eps + 1e-3:
                v.append(f"inconfort {disc:.2f} > epsilon {comfort_eps:.2f}")
        return v

    def evaluate(self, choice, times, label=""):
        """choice : liste de variantes (une par etape) ; times : durees (h)."""
        rows, arr = [], self.arrivals(times)
        for i in range(1, self.n + 1):
            r = self.row(i, choice[i - 1])
            m = self.leg_metrics(r, times[i - 1])
            late = max(0.0, arr[i - 1] - self.latest[i])
            early = max(0.0, self.earliest[i] - arr[i - 1])
            rows.append(dict(leg_no=i, leg_id=r.leg_id, variant=r.variant, from_port=r.from_port, to_port=r.to_port,
                             distance_nm=r.distance_nm, hs_m=r.hs_m, time_h=times[i - 1], arrival_h=arr[i - 1],
                             late_h=late, early_h=early, **m))
        df = pd.DataFrame(rows)
        obj = sum(self.leg_objective(self.row(i, choice[i - 1]), times[i - 1]) for i in range(1, self.n + 1)) \
            + self.p["late_penalty_eur_h"] * df.late_h.iloc[-1] + self.p["late_penalty_stop_eur_h"] * df.late_h.iloc[:-1].sum()
        viol = self.check_plan(choice, times)
        total = dict(scenario=label, fuel_t=df.fuel_t.sum(), cost_eur=df.cost_eur.sum(), co2_t=df.co2_t.sum(),
                     discomfort=df.discomfort.sum(), late_h=df.late_h.iloc[-1], late_sum_h=df.late_h.sum(),
                     early_h=df.early_h.sum(), duration_h=arr[-1], objective_eur=obj,
                     feasible=not viol)
        return total, df

    # -- reference : variante 'direct' (ou 1re)
    #    "schedule"      : duree de chaque etape = duree prevue par l'horaire publie (arrivee suivante - depart precedent) ;
    #    "service_speed" : vitesse de service constante dans l'eau.
    def baseline(self, label=None):
        mode = self.p.get("baseline_mode", "auto")
        if mode == "auto":
            mode = "schedule" if self.planned_arr is not None else "service_speed"
        if mode == "schedule" and self.planned_arr is None:
            raise ValueError("baseline_mode='schedule' demande planned_departure_h / planned_arrival_h dans itinerary.csv")
        if label is None:
            label = "Reference (horaire publie)" if mode == "schedule" else "Reference (vitesse de service constante)"
        choice, times = [], []
        for i in range(1, self.n + 1):
            v = self.variants[i]
            r = v[v.variant == "direct"].iloc[0] if (v.variant == "direct").any() else v.iloc[0]
            choice.append(r.variant)
            tmin, tmax = self.bounds(r)
            if mode == "schedule":
                t = self.planned_arr[i] - self.planned_dep[i - 1]
            else:
                sog = max(float(self.ship.v_service_kn) - self.p["delta_hs_kn_per_m"] * r.hs_loss_m, 1e-3)
                t = r.distance_nm / sog
            times.append(min(max(t, tmin), tmax))
        return (choice, times) + self.evaluate(choice, times, label)

    # -- (A) optimisation continue (SciPy) pour des variantes FIXEES
    def solve_fixed(self, choice, comfort_eps=None):
        """Retourne les durees optimales (liste) ou None si aucun plan realisable n'est trouve.

        Validation : statut du solveur, bornes, fenetres, retard max, confort (check_plan).  Si trust-constr n'a pas
        converge ou viole une contrainte, un second solveur (SLSQP) est essaye ; le meilleur plan VALIDE est retenu.
        Le diagnostic est dans self.last_info.
        """
        from scipy.optimize import Bounds, LinearConstraint
        n, p = self.n, self.p
        rows = [self.row(i, choice[i - 1]) for i in range(1, n + 1)]
        bnds = [self.bounds(r) for r in rows]
        scale = 1e3
        prices = []
        for r in rows:
            f = float(r.eca_fraction)
            price = (1 - f) * p["price_hfo_eur_t"] + f * p["price_mgo_eur_t"]
            co2f = (1 - f) * p["co2_factor_hfo"] + f * p["co2_factor_mgo"]
            ets = float(r["ets_share"]) if "ets_share" in r.index and pd.notna(r["ets_share"]) else 1.0
            prices.append(price + p["co2_price_eur_t"] * ets * co2f)
        q = [max(0.0, r.hs_m - p["hs_comfort_threshold_m"]) ** 2 for r in rows]
        c_ = [p["delta_hs_kn_per_m"] * r.hs_loss_m for r in rows]
        d_ = [float(r.distance_nm) for r in rows]

        def obj(z):
            t, L = z[:n], z[n:]
            return (sum(self.leg_objective(r, ti) for r, ti in zip(rows, t)) + p["late_penalty_eur_h"] * L[-1] + p["late_penalty_stop_eur_h"] * L[:-1].sum()) / scale

        def jac(z):
            g = np.zeros(2 * n)
            for i in range(n):
                t = z[i]
                v = d_[i] / t + c_[i]
                dF = self.kappa * v ** (self.nexp - 1.0) * (c_[i] - (self.nexp - 1.0) * d_[i] / t) + self.hotel_t_h
                g[i] = (prices[i] * dF + p["comfort_weight_eur"] * q[i]) / scale
            g[n:2 * n - 1] = p["late_penalty_stop_eur_h"] / scale
            g[2 * n - 1] = p["late_penalty_eur_h"] / scale
            return g

        A, lb, ub = [], [], []
        S = lambda j: float(sum(self.stay[1:j]))
        for j in range(1, n + 1):
            row = np.zeros(2 * n); row[n + j - 1] = 1.0; row[:j] = -1.0       # L_j - sum t >= S_j - latest_j
            A.append(row); lb.append(S(j) - self.latest[j]); ub.append(np.inf)
            row = np.zeros(2 * n); row[:j] = 1.0                              # sum t >= earliest_j - S_j
            A.append(row); lb.append(self.earliest[j] - S(j)); ub.append(np.inf)
        if comfort_eps is not None:
            row = np.zeros(2 * n); row[:n] = q                                # sum q_i t_i <= eps
            A.append(row); lb.append(-np.inf); ub.append(comfort_eps)
        A, lb, ub = np.array(A), np.array(lb), np.array(ub)
        t0 = np.array([min(max(d_[i] / float(self.ship.v_service_kn), bnds[i][0]), bnds[i][1]) for i in range(n)])
        arr = self.arrivals(list(t0))
        L0 = np.array([min(max(0.0, arr[j - 1] - self.latest[j]), p["max_late_h"]) for j in range(1, n + 1)])
        lo = np.array([b[0] for b in bnds] + [0.0] * n); hi = np.array([b[1] for b in bnds] + [p["max_late_h"]] * n)
        z0 = np.concatenate([t0, L0])

        def accept(x):
            t = list(np.clip(x[:n], lo[:n], hi[:n]))
            return t, self.check_plan(choice, t, comfort_eps)

        cands, info = [], []
        res = minimize(obj, z0, jac=jac, method="trust-constr", bounds=Bounds(lo, hi),
                       constraints=[LinearConstraint(A, lb, ub)], options={"maxiter": 1500, "gtol": 1e-8, "xtol": 1e-9})
        t, viol = accept(res.x)
        info.append(("trust-constr", int(res.status), res.message, len(viol)))
        if int(res.status) in (1, 2) and not viol:
            cands.append(t)
        else:                                   # second avis : SLSQP (contraintes lineaires en inegalites)
            cons = [{"type": "ineq", "fun": (lambda z, A=A, lb=lb: (A @ z - lb)[np.isfinite(lb)]),
                     "jac": (lambda z, A=A, lb=lb: A[np.isfinite(lb)])},
                    {"type": "ineq", "fun": (lambda z, A=A, ub=ub: (ub - A @ z)[np.isfinite(ub)]),
                     "jac": (lambda z, A=A, ub=ub: -A[np.isfinite(ub)])}]
            for start in (res.x, z0):
                r2 = minimize(obj, np.clip(start, lo, hi), jac=jac, method="SLSQP", bounds=list(zip(lo, hi)),
                              constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
                t2, v2 = accept(r2.x)
                info.append(("SLSQP", int(r2.status), r2.message, len(v2)))
                if not v2:
                    cands.append(t2)
        self.last_info = dict(solver=info)
        if not cands:
            return None
        return min(cands, key=lambda tt: self.evaluate(choice, tt)[0]["objective_eur"])

    # -- (B) variantes + vitesses continues : enumeration des combinaisons de variantes
    def solve_enumerate(self, comfort_eps=None, label="Optimise (SciPy, enumeration des variantes)"):
        best = None
        names = [list(self.variants[i].variant) for i in range(1, self.n + 1)]
        for choice in itertools.product(*names):
            t = self.solve_fixed(list(choice), comfort_eps)
            if t is None:
                continue
            tot, df = self.evaluate(list(choice), t, label)
            if best is None or tot["objective_eur"] < best[2]["objective_eur"]:
                best = (list(choice), t, tot, df)
        return best

    # -- (C) MILP (OR-Tools) : choix (variante, duree) parmi une grille de durees
    def solve_milp(self, k_times=15, comfort_eps=None, time_limit_s=60, label="Optimise (MILP OR-Tools)"):
        """MILP sur grille. total['milp_status'] vaut 'OPTIMAL' (optimum PROUVE sur la grille) ou 'FEASIBLE' (non prouve)."""
        from ortools.linear_solver import pywraplp
        n, p = self.n, self.p
        solver = pywraplp.Solver.CreateSolver("SCIP") or pywraplp.Solver.CreateSolver("CBC")
        if solver is None:
            raise RuntimeError("Aucun solveur MILP disponible dans OR-Tools")
        solver.SetTimeLimit(int(time_limit_s * 1000))
        opts, x, T, disc = {}, {}, {}, {}
        for i in range(1, n + 1):
            opts[i] = []
            for _, r in self.variants[i].iterrows():
                tmin, tmax = self.bounds(r)
                for t in np.linspace(tmin, tmax, k_times):
                    opts[i].append((r, float(t)))
            for o, (r, t) in enumerate(opts[i]):
                x[i, o] = solver.BoolVar(f"x_{i}_{o}")
            solver.Add(sum(x[i, o] for o in range(len(opts[i]))) == 1)
            T[i] = sum(x[i, o] * opts[i][o][1] for o in range(len(opts[i])))
            disc[i] = sum(x[i, o] * opts[i][o][1] * max(0.0, opts[i][o][0].hs_m - p["hs_comfort_threshold_m"]) ** 2
                          for o in range(len(opts[i])))
        late = {}
        for j in range(1, n + 1):
            A = sum(T[i] for i in range(1, j + 1)) + sum(self.stay[1:j])
            late[j] = solver.NumVar(0, p["max_late_h"], f"L_{j}")
            solver.Add(late[j] >= A - self.latest[j])
            solver.Add(A >= self.earliest[j])
        if comfort_eps is not None:
            solver.Add(sum(disc[i] for i in range(1, n + 1)) <= comfort_eps)
        solver.Minimize(sum(x[i, o] * self.leg_objective(*opts[i][o]) for i in range(1, n + 1) for o in range(len(opts[i])))
                        + p["late_penalty_eur_h"] * late[n] + p["late_penalty_stop_eur_h"] * sum(late[j] for j in range(1, n)))
        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            return None
        choice, times = [], []
        for i in range(1, n + 1):
            o = max(range(len(opts[i])), key=lambda q: x[i, q].solution_value())
            choice.append(opts[i][o][0].variant)
            times.append(opts[i][o][1])
        tot, df = self.evaluate(choice, times, label)
        bound = solver.Objective().BestBound()
        tot["milp_status"] = "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
        tot["milp_gap"] = abs(solver.Objective().Value() - bound) / max(1.0, abs(solver.Objective().Value()))
        tot["k_times"] = k_times
        return choice, times, tot, df


def make_problem(backend, params=None, legs=None, itin=None):
    p = {**DEFAULT_PARAMS, **(params or backend.p)}
    ship = backend.d["ship"].set_index("id").loc[p["ship_id"]]
    return Problem(backend.leg_constraints() if legs is None else legs, backend.itinerary() if itin is None else itin, ship, p)


# ----------------------------------------------------------------------------
# 5. FRONT DE PARETO (epsilon-contrainte), ROBUSTESSE MULTI-SCENARIOS
# ----------------------------------------------------------------------------

def pareto_front(legs, itin, ship_row, params, n_points=12):
    """Front cout / inconfort par epsilon-contrainte, resolu EXACTEMENT (SciPy + enumeration, optimum global par sous-probleme).

    cout = carburant + CO2 + penalite de retard final (poids de confort = 0 dans l'objectif) ; inconfort = somme t*max(0,Hs-seuil)^2.
    Retourne un DataFrame des points NON DOMINES (tries par inconfort croissant).
    """
    base = {**params, "comfort_weight_eur": 0.0}
    P0 = Problem(legs, itin, ship_row, base)
    ref = P0.solve_enumerate()                                   # optimum economique (inconfort libre)
    Pm = Problem(legs, itin, ship_row, {**params, "comfort_weight_eur": 1e6})
    low = Pm.solve_enumerate()                                   # plan le plus confortable
    d_hi, d_lo = ref[2]["discomfort"], low[2]["discomfort"]
    pts = []
    for eps in np.linspace(d_lo, d_hi, n_points):
        r = P0.solve_enumerate(comfort_eps=float(eps) + 1e-6)
        if r is None:
            continue
        tot = r[2]
        pts.append(dict(eps=float(eps), cost_obj_eur=tot["objective_eur"], fuel_t=tot["fuel_t"], co2_t=tot["co2_t"],
                        discomfort=tot["discomfort"], late_h=tot["late_h"], duration_h=tot["duration_h"],
                        variantes="-".join(v[0] for v in r[0])))
    df = pd.DataFrame(pts)
    if df.empty:
        return df
    keep = []
    for i, a in df.iterrows():
        dom = ((df.cost_obj_eur <= a.cost_obj_eur + 1e-6) & (df.discomfort <= a.discomfort + 1e-6) &
               ((df.cost_obj_eur < a.cost_obj_eur - 1e-6) | (df.discomfort < a.discomfort - 1e-6))).any()
        keep.append(not dom)
    out = df[keep].copy()
    out = out.assign(_k=out.cost_obj_eur.round(1), _d=out.discomfort.round(2)).drop_duplicates(subset=["_k", "_d"]).drop(columns=["_k", "_d"])
    return out.sort_values("discomfort").reset_index(drop=True)


def solve_milp_robust(problems, probs, k_times=15, comfort_eps=None, time_limit_s=60):
    """Plan UNIQUE (variantes + durees) minimisant le COUT ESPERE sur plusieurs scenarios meteo (programmation stochastique
    a une etape : la decision est prise avant de connaitre la meteo).  Les durees doivent etre realisables dans TOUS les scenarios.

    problems : dict {nom: Problem} (meme navire, meme itineraire, meteo differente) ; probs : dict {nom: probabilite}.
    Retourne (choice, times, {nom: (total, df)}) ou None.
    """
    from ortools.linear_solver import pywraplp
    names = list(problems)
    pr = np.array([probs[k] for k in names], float)
    if abs(pr.sum() - 1.0) > 1e-6:
        raise ValueError("Les probabilites doivent sommer a 1")
    P0 = problems[names[0]]
    n, p = P0.n, P0.p
    solver = pywraplp.Solver.CreateSolver("SCIP") or pywraplp.Solver.CreateSolver("CBC")
    solver.SetTimeLimit(int(time_limit_s * 1000))
    opts, x, T, disc = {}, {}, {}, {}
    for i in range(1, n + 1):
        opts[i] = []
        for var in P0.variants[i].variant:
            rows = [problems[k].row(i, var) for k in names]
            b = [problems[k].bounds(r) for k, r in zip(names, rows)]
            tmin, tmax = max(x_[0] for x_ in b), min(x_[1] for x_ in b)
            if tmin > tmax:
                continue
            for t in np.linspace(tmin, tmax, k_times):
                opts[i].append((var, rows, float(t)))
        for o in range(len(opts[i])):
            x[i, o] = solver.BoolVar(f"x_{i}_{o}")
        solver.Add(sum(x[i, o] for o in range(len(opts[i]))) == 1)
        T[i] = sum(x[i, o] * opts[i][o][2] for o in range(len(opts[i])))
        disc[i] = sum(x[i, o] * opts[i][o][2] * float(np.dot(pr, [max(0.0, r.hs_m - p["hs_comfort_threshold_m"]) ** 2 for r in opts[i][o][1]]))
                      for o in range(len(opts[i])))
    late = {}
    for j in range(1, n + 1):
        A = sum(T[i] for i in range(1, j + 1)) + sum(P0.stay[1:j])
        late[j] = solver.NumVar(0, p["max_late_h"], f"L_{j}")
        solver.Add(late[j] >= A - P0.latest[j])
        solver.Add(A >= P0.earliest[j])
    if comfort_eps is not None:
        solver.Add(sum(disc[i] for i in range(1, n + 1)) <= comfort_eps)

    def exp_obj(i, o):
        var, rows, t = opts[i][o]
        return float(sum(w * problems[k].leg_objective(r, t) for w, k, r in zip(pr, names, rows)))
    solver.Minimize(sum(x[i, o] * exp_obj(i, o) for i in range(1, n + 1) for o in range(len(opts[i])))
                    + p["late_penalty_eur_h"] * late[n] + p["late_penalty_stop_eur_h"] * sum(late[j] for j in range(1, n)))
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None
    choice, times = [], []
    for i in range(1, n + 1):
        o = max(range(len(opts[i])), key=lambda q: x[i, q].solution_value())
        choice.append(opts[i][o][0]); times.append(opts[i][o][2])
    out = {k: problems[k].evaluate(choice, times, f"Plan robuste sous meteo {k}") for k in names}
    out["_status"] = "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
    return choice, times, out


def solve_robust_exact(problems, probs, tol_eur=0.01, max_iter=60):
    """Meme probleme que solve_milp_robust, resolu dans le CONTINU par plans secants (Kelley), sans grille de durees.

    Pour des variantes fixees, le cout espere est une somme de fonctions convexes d'une seule duree : chaque iteration resout un
    programme lineaire (borne INFERIEURE) et evalue le plan obtenu (borne SUPERIEURE).  L'arret a tol_eur prouve l'optimum.
    A utiliser pour les regrets et l'EVPI : sur grille, l'ecart de discretisation (quelques centaines d'EUR) est du meme ordre
    que la quantite mesuree et la fausse.  Retourne (choice, times, {nom: (total, df), "_status", "_lower_eur", "_upper_eur"}) ou None.
    """
    names = list(problems)
    pr = np.array([probs[k] for k in names], float)
    if abs(pr.sum() - 1.0) > 1e-6:
        raise ValueError("Les probabilites doivent sommer a 1")
    P0 = problems[names[0]]
    n, p = P0.n, P0.p
    best, lowers = None, []
    for choice in itertools.product(*[list(P0.variants[i].variant) for i in range(1, n + 1)]):
        rows = [[problems[k].row(i, choice[i - 1]) for k in names] for i in range(1, n + 1)]
        bnd = [[problems[k].bounds(r) for k, r in zip(names, rs)] for rs in rows]
        lo, hi = [max(b[0] for b in bs) for bs in bnd], [min(b[1] for b in bs) for bs in bnd]
        if any(a > b for a, b in zip(lo, hi)):
            continue

        def cost(i, t):
            return float(sum(w * problems[k].leg_objective(r, t) for w, k, r in zip(pr, names, rows[i])))
        A, b = [], []                                                # variables : durees (n), retards (n), couts d'etape (n)
        for j in range(1, n + 1):
            stay = sum(P0.stay[1:j])
            a = np.zeros(3 * n); a[:j] = 1.0; a[n + j - 1] = -1.0; A.append(a); b.append(P0.latest[j] - stay)
            a = np.zeros(3 * n); a[:j] = -1.0; A.append(a); b.append(stay - P0.earliest[j])

        def cut(i, t):
            h = 1e-5
            g = (cost(i, t + h) - cost(i, t - h)) / (2 * h)
            a = np.zeros(3 * n); a[i] = g; a[2 * n + i] = -1.0; A.append(a); b.append(g * t - cost(i, t))
        for i in range(n):
            for t in np.linspace(lo[i], hi[i], 15):
                cut(i, float(t))
        pen = np.r_[np.full(n - 1, p["late_penalty_stop_eur_h"]), p["late_penalty_eur_h"]]
        c = np.r_[np.zeros(n), pen, np.ones(n)]
        box = list(zip(lo, hi)) + [(0.0, p["max_late_h"])] * n + [(None, None)] * n
        for _ in range(max_iter):
            r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=box, method="highs")
            if r.status != 0:
                break
            t = r.x[:n]
            up = sum(cost(i, float(t[i])) for i in range(n)) + float(pen @ r.x[n:2 * n])
            if up - r.fun <= tol_eur:
                break
            for i in range(n):
                cut(i, float(t[i]))
        if r.status != 0:
            continue
        lowers.append(float(r.fun))
        if best is None or up < best[2]:
            best = (list(choice), [float(x) for x in t], up)
    if best is None:
        return None
    choice, times, up = best
    out = {k: problems[k].evaluate(choice, times, f"Plan robuste sous meteo {k}") for k in names}
    out.update(_status="OPTIMAL" if up - min(lowers) <= 2 * tol_eur else "FEASIBLE", _lower_eur=min(lowers), _upper_eur=up)
    return choice, times, out


def cross_evaluate(plans, problems, probs=None):
    """Matrice plan x meteo : objectif, carburant, retard, inconfort et realisabilite de chaque plan sous chaque meteo.

    plans : {nom_plan: (choice, times)} ; problems : {nom_meteo: Problem}.  Une colonne 'cout_espere' est ajoutee si probs est fourni.
    """
    rows = []
    for pn, (choice, times) in plans.items():
        for wn, P in problems.items():
            tot, _ = P.evaluate(choice, times)
            viol = P.check_plan(choice, times)
            rows.append(dict(plan=pn, meteo=wn, objective_eur=tot["objective_eur"], fuel_t=tot["fuel_t"], late_h=tot["late_h"],
                             discomfort=tot["discomfort"], realisable=not viol, violation=(viol[0] if viol else "")))
    df = pd.DataFrame(rows)
    if probs is not None:
        w = df.meteo.map(probs)
        df["poids"] = w
    return df

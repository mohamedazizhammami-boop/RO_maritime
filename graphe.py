"""graphe.py : le graphe Neo4j comme source des donnees du projet (lecture, chargement, comparaison avec les fichiers).

Tout ce qui entre dans l'optimisation est dans le graphe : navire, ports, escales et horaires, etapes, reglements, et les 103 meteos
(3 mers types et 100 departs de novembre). Les meteos partagent les memes zones :
    (:WeatherScenario {id, kind})-[:OBSERVED {hs_m, hs_mean_m, dir_factor, waves_from_deg}]->(:WeatherZone)<-[:CROSSES]-(:Leg)
Changer de mer ne demande donc aucun rechargement. Les prix et hypotheses du modele restent dans config.py.

    lire_graphe(driver)  -> Donnees lues dans Neo4j          lire_fichiers() -> les memes, lues dans les CSV (mode secours)
    charger_projet(driver) -> ecrit tout le projet dans la base (MERGE : ne supprime rien, sauf wipe=True)
"""
import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd

from maritime_core import (CYPHER_ITIN, CYPHER_LEGS_METEO, DEFAULT_PARAMS, Backend, Problem, _rows, load_data, load_into_neo4j, scale_weather,
                           with_tolerance)

HERE = os.path.dirname(os.path.abspath(__file__))
MERS = ("data_ete", "data_moderee", "data_tempete")
COL_LEGS = ["scenario", "leg_id", "leg_no", "variant", "distance_nm", "ets_share", "from_port", "to_port", "hs_m", "hs_mean_m", "dir_factor",
            "waves_from_deg", "speed_limit_kn", "speed_fraction", "eca_fraction"]
COL_ITIN = ["stop_no", "locode", "stay_h", "earliest_arrival_h", "latest_arrival_h", "planned_arrival_h", "planned_departure_h"]
COL_PORTS = ["locode", "name", "lat", "lon", "max_loa_m", "max_draft_m"]
COL_NAVIRE = ["id", "name", "gt", "loa_m", "draft_m", "passengers", "v_min_kn", "v_service_kn", "v_max_kn", "cons_service_t_per_day", "hotel_load_t_per_day"]
CLES = dict(legs=["scenario", "leg_id"], itin=["stop_no"], ports=["locode"], navire=["id"])


class GrapheIncomplet(Exception):
    """La base repond, mais elle ne contient pas (ou pas entierement) la croisiere."""


@dataclass
class Donnees:
    """Entrees de l'optimisation, quelle que soit leur origine."""
    origine: str                       # "neo4j" ou "fichiers"
    legs: pd.DataFrame
    itin: pd.DataFrame
    ports: pd.DataFrame
    navire: pd.DataFrame
    signature: str = field(init=False)

    def __post_init__(self):
        for nom, cols in (("legs", COL_LEGS), ("itin", COL_ITIN), ("ports", COL_PORTS), ("navire", COL_NAVIRE)):
            df = getattr(self, nom)
            manque = [c for c in cols if c not in df.columns]
            if manque or df.empty:
                raise GrapheIncomplet(f"{nom} : {'aucune ligne' if df.empty else 'il manque ' + ', '.join(manque)}")
            df = df[cols].sort_values(CLES[nom]).reset_index(drop=True)
            for c in cols:                       # memes types dans les deux modes : un entier Neo4j vaut le meme nombre qu'un reel pandas
                if c in ("leg_no", "stop_no"):
                    df[c] = df[c].astype(int)
                elif c not in ("scenario", "leg_id", "variant", "from_port", "to_port", "locode", "name", "id"):
                    df[c] = pd.to_numeric(df[c]).astype(float).round(6)
            setattr(self, nom, df)
        n = self.legs.groupby("scenario").leg_id.nunique()
        if n.min() < n.max() or self.legs[["hs_m", "hs_mean_m", "dir_factor", "distance_nm"]].isna().any().any():
            raise GrapheIncomplet("certaines meteos ne couvrent pas toutes les etapes")
        self.signature = hashlib.sha256("".join(getattr(self, n).to_csv(index=False) for n in CLES).encode()).hexdigest()[:16]

    def etapes(self, scenario):
        l = self.legs[self.legs.scenario == scenario]
        if l.empty:
            raise GrapheIncomplet(f"meteo absente : {scenario}")
        return l.drop(columns="scenario").sort_values(["leg_no", "variant"]).reset_index(drop=True)

    def probleme(self, scenario, params=None, tol=None, hs_factor=1.0):
        p = {**DEFAULT_PARAMS, **(params or {})}
        itin = self.itin if tol is None else with_tolerance(self.itin, tol)
        return Problem(scale_weather(self.etapes(scenario), hs_factor), itin, self.navire.set_index("id").loc[p["ship_id"]], p)

    def ports_refuses(self, params=None):
        """Escales de la croisiere ou le navire ne passe pas (longueur ou tirant d'eau)."""
        p = {**DEFAULT_PARAMS, **(params or {})}
        s, pt = self.navire.set_index("id").loc[p["ship_id"]], self.ports[self.ports.locode.isin(self.itin.locode)]
        return list(pt[(pt.max_loa_m < s.loa_m) | (pt.max_draft_m < s.draft_m + p["draft_margin_m"])].locode)

    def ecarts(self, autre):
        """Valeurs qui different d'un autre jeu de donnees : [(table, cle, colonne, ici, la-bas)]."""
        out = []
        for nom, cle in CLES.items():
            a, b = getattr(self, nom).set_index(cle), getattr(autre, nom).set_index(cle)
            if not a.index.equals(b.index):
                out += [(nom, k, "(ligne)", "presente" if k in a.index else "absente", "presente" if k in b.index else "absente") for k in a.index.symmetric_difference(b.index)]
            k = a.index.intersection(b.index)
            for c in a.columns:
                x, y = a.loc[k, c], b.loc[k, c]
                d = ~((x == y) | (x.isna() & y.isna()))
                out += [(nom, i, c, x[i], y[i]) for i in k[d.values]]
        return out


def lire_fichiers(root=HERE, params=None):
    """Mode sans base : memes donnees, lues dans les CSV avec les equivalents pandas des requetes Cypher."""
    v = pd.read_csv(os.path.join(root, "data_novembre", "direction_scenarios.csv"))
    h = pd.read_csv(os.path.join(root, "data_novembre", "hs_novembre.csv"))
    nom = {"facteur_direction": "dir_factor", "vagues_de_deg": "waves_from_deg"}
    base = {s: Backend(load_data(os.path.join(root, s)), params) for s in MERS}
    out = [b.leg_constraints().merge(v[v.scenario == s].rename(columns=nom), on="leg_id") for s, b in base.items()]
    mod = base["data_moderee"].leg_constraints().drop(columns=["hs_m", "hs_mean_m"])
    out.append(h[["depart", "leg_id", "hs_m", "hs_mean_m", *nom]].rename(columns={"depart": "scenario", **nom}).merge(mod, on="leg_id"))
    d = base["data_moderee"].d
    return Donnees("fichiers", pd.concat(out, ignore_index=True), d["itinerary"], d["ports"], d["ship"])


def _lire(driver, database):
    kw = {"database_": database} if database else {}
    return lambda q, **prm: pd.DataFrame([r.data() for r in driver.execute_query(q, parameters_=prm, **kw).records])


def lire_graphe(driver, params=None, database=None):
    """Lit dans Neo4j tout ce dont l'optimiseur a besoin. GrapheIncomplet si la croisiere n'y est pas."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    q = _lire(driver, database)
    n = q("MATCH (s:Ship {id: $ship}) RETURN properties(s) AS s", ship=p["ship_id"])
    if n.empty:
        raise GrapheIncomplet("aucun navire dans la base")
    legs = q(CYPHER_LEGS_METEO, route=p["route_id"], ship=p["ship_id"], scenario=None)
    return Donnees("neo4j", legs, q(CYPHER_ITIN, route=p["route_id"]), q("MATCH (p:Port) RETURN properties(p) AS p").p.apply(pd.Series),
                   n.s.apply(pd.Series))


def contenu(driver, database=None):
    """Nombre de noeuds par type : {} si la base est vide."""
    d = _lire(driver, database)("MATCH (n) UNWIND coalesce(labels(n), ['']) AS l RETURN l, count(*) AS n ORDER BY l")
    return {} if d.empty else dict(zip(d.l, d.n))


def charger_meteos(driver, root=HERE, params=None, database=None):
    """Ajoute les 103 meteos au graphe (les etapes et zones doivent deja y etre)."""
    f = lire_fichiers(root, params).legs
    f = f[["scenario", "leg_id", "hs_m", "hs_mean_m", "dir_factor", "waves_from_deg"]].assign(kind=np.where(f.scenario.isin(MERS), "mer type", "novembre"))
    kw = {"database_": database} if database else {}
    driver.execute_query("CREATE CONSTRAINT ws_id IF NOT EXISTS FOR (m:WeatherScenario) REQUIRE m.id IS UNIQUE", **kw)
    driver.execute_query(
        "UNWIND $rows AS row MATCH (:Leg {id: row.leg_id})-[:CROSSES]->(w:WeatherZone) "
        "MERGE (m:WeatherScenario {id: row.scenario}) SET m.kind = row.kind "
        "MERGE (m)-[o:OBSERVED]->(w) "
        "SET o.hs_m = row.hs_m, o.hs_mean_m = row.hs_mean_m, o.dir_factor = row.dir_factor, o.waves_from_deg = row.waves_from_deg",
        parameters_={"rows": _rows(f)}, **kw)


def charger_projet(driver, root=HERE, params=None, database=None, wipe=False):
    """Ecrit tout le projet dans la base. Rejouable : remet les valeurs des fichiers. wipe=True efface D'ABORD toute la base."""
    load_into_neo4j(driver, load_data(os.path.join(root, "data_moderee")), params, database, wipe=wipe)
    charger_meteos(driver, root, params, database)
    return lire_graphe(driver, params, database)


# ---------------------------------------------------------------------------------------------- modifications demandees par l'utilisateur
def ecrire_vagues(driver, scenario, leg_id, hs_m, database=None):
    """Change la hauteur de vagues d'une etape pour une meteo (la moyenne ne depasse jamais le maximum)."""
    driver.execute_query("MATCH (:WeatherScenario {id: $s})-[o:OBSERVED]->(:WeatherZone)<-[:CROSSES]-(:Leg {id: $l}) "
                         "SET o.hs_m = $v, o.hs_mean_m = CASE WHEN o.hs_mean_m > $v THEN $v ELSE o.hs_mean_m END",
                         parameters_=dict(s=scenario, l=leg_id, v=float(hs_m)), **({"database_": database} if database else {}))


def ecrire_tirant(driver, locode, max_draft_m, database=None):
    driver.execute_query("MATCH (p:Port {locode: $c}) SET p.max_draft_m = $v", parameters_=dict(c=locode, v=float(max_draft_m)),
                         **({"database_": database} if database else {}))


class _Transaction:
    """Se presente comme un pilote, mais execute tout dans une seule transaction : les fonctions ci-dessus marchent sans changement."""

    def __init__(self, tx):
        self.tx = tx

    def verify_connectivity(self):
        pass

    def execute_query(self, q, parameters_=None, database_=None):
        return SimpleNamespace(records=list(self.tx.run(q, parameters_ or {})))


@contextmanager
def essai(driver, modifs, database=None, delai=10):
    """Ecrit les modifications d'UN visiteur dans une transaction, laisse lire le graphe modifie, puis ANNULE tout.

    modifs : {("vagues", scenario, leg_id): metres, ("tirant", locode): metres}. Les autres visiteurs ne voient jamais ces valeurs."""
    with driver.session(**({"database": database} if database else {})) as s:
        tx = s.begin_transaction(timeout=delai)
        try:
            t = _Transaction(tx)
            for (quoi, *cle), v in sorted(modifs.items()):          # toujours le meme ordre : deux visiteurs ne se bloquent pas
                (ecrire_vagues if quoi == "vagues" else ecrire_tirant)(t, *cle, v)
            yield t
        finally:
            tx.close()                                              # sans commit : le serveur annule


def requete_libre(driver, cypher, database=None, limite=500):
    """Requete tapee par l'utilisateur, en acces lecture : le serveur refuse toute ecriture."""
    with driver.session(default_access_mode="READ", **({"database": database} if database else {})) as s:
        return pd.DataFrame([r.data() for r in s.execute_read(lambda tx: tx.run(cypher).fetch(limite))])

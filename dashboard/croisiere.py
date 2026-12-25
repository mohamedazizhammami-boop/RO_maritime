"""croisiere.py : la passerelle, c'est-à-dire la croisière rejouée sur une carte, les deux plans en même temps.

La page passerelle.html (SVG et JavaScript) est complétée ici avec les données. Elle n'appelle aucun site : la même page
sert dans le tableau de bord et en fichier autonome à ouvrir dans n'importe quel navigateur.
"""
import json
import math
import os

import pandas as pd
import streamlit as st

from dashboard.commun import ORANGE, ROOT, VILLES, etape, source

BLEU_NUIT = "#3987e5"                                  # le bleu du plan optimisé, éclairci pour le fond sombre


def _xy(lon, lat):
    return round(lon * 60, 1), round(-math.degrees(math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))) * 60, 1)


@st.cache_data
def _fond():
    with open(os.path.join(ROOT, "dashboard", "littoral.json"), encoding="utf-8") as f:
        cote = json.load(f)["polygons"]
    terre = "".join("M" + "L".join(f"{x},{y}" for x, y in (_xy(*c) for c in p)) + "Z" for p in cote)
    g = pd.read_csv(os.path.join(ROOT, "route_geometry.csv")).sort_values(["leg_id", "seq"])
    return terre, {k: [_xy(a, b) for a, b in zip(v.lon, v.lat)] for k, v in g.groupby("leg_id")}


def _fleche(pts, de):
    """Milieu de l'étape, décalé d'un côté de la route, et rotation d'une flèche dessinée vers le sud."""
    long = [0.0]
    for a, b in zip(pts, pts[1:]):
        long.append(long[-1] + math.dist(a, b))
    k = next(i for i in range(1, len(pts)) if long[i] >= long[-1] / 2)
    (x0, y0), (x1, y1) = pts[k - 1], pts[k]
    u = (long[-1] / 2 - long[k - 1]) / ((long[k] - long[k - 1]) or 1)
    n = math.dist((x0, y0), (x1, y1)) or 1
    return [round(x0 + u * (x1 - x0) - 34 * (y1 - y0) / n, 1), round(y0 + u * (y1 - y0) + 34 * (x1 - x0) / n, 1), round(de)]


def page(P, ref, opt, kpi):
    """HTML complet de la passerelle. kpi : liste de (libellé, valeur, écart)."""
    terre, routes = _fond()
    pt = source().ports.set_index("locode")
    ports = {c: _xy(pt.lon[c], pt.lat[c]) for c in P.itin.locode}
    trace = lambda r: [ports[r.from_port]] + routes[r.leg_id] + [ports[r.to_port]]
    plans = []
    for nom, coul, b in (("Horaire publié", ORANGE, ref), ("Plan optimisé", BLEU_NUIT, opt)):
        plans.append(dict(nom=nom, coul=coul, legs=[
            dict(dep=r.arrival_h - r.time_h, arr=r.arrival_h, pts=trace(r), v=round(r.v_sog_kn, 1), fuel=r.fuel_t, a=VILLES[r.to_port],
                 prevu=P.planned_arr[r.leg_no]) for r in b["df"].itertuples()]))
    ancre = {"ITGOA": (0, -20, "middle"), "ITNAP": (18, 5, "start"), "ITPMO": (16, 24, "start"), "TNTUN": (0, 30, "middle"),
             "ESBCN": (-16, 5, "end"), "FRMRS": (0, -20, "middle")}
    noms = [dict(x=ports[c][0], y=ports[c][1], n=VILLES[c], a=ancre[c]) for c in dict.fromkeys(P.itin.locode)]
    vues, pris = [], set(opt["df"].leg_id)
    for r in P.legs.itertuples():
        pts, choisie = trace(r), r.leg_id in pris
        vues.append(dict(pts=pts, alt=not choisie, h=r.hs_m, w=_fleche(pts, r.waves_from_deg) if choisie and r.hs_m > .05 else None,
                         t=f"{etape(r)}{' (route côtière)' if r.variant == 'alt' else ''} : {r.distance_nm:.0f} milles, vagues de {r.hs_m:.1f} m".replace(".", ",")))
    quai = [dict(n=VILLES[c], a=max(0.0, P.planned_arr[i]) if i else 0.0, b=P.planned_dep[i] if i < P.n else P.planned_arr[i]) for i, c in enumerate(P.itin.locode)]
    (x0, y0), (x1, y1) = _xy(-0.2, 45.1), _xy(15.6, 36.15)
    d = dict(plans=plans, noms=noms, routes=vues, ports=quai, fin=max(ref["fin"], opt["fin"]))
    h = "".join(f'<div class=k><span>{a}</span><strong>{b}</strong><span>{c}</span></div>' for a, b, c in kpi)
    with open(os.path.join(ROOT, "dashboard", "passerelle.html"), encoding="utf-8") as f:
        s = f.read()
    for k, v in dict(KPI=h, VB=f"{x0} {y0} {x1 - x0:.1f} {y1 - y0:.1f}", TERRE=terre,
                     DONNEES=json.dumps(d, ensure_ascii=False).replace("</", "<\\/")).items():
        s = s.replace(f"@@{k}@@", v)
    return s


def afficher(s):
    st.iframe(s, height="content")


def fichier(s, titre):
    """La même page, à ouvrir sans Python ni Internet."""
    return ('<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{titre}</title><style>body{{background:#F3F6FA}}main{{max-width:1240px;margin:28px auto;padding:0 16px}}h1{{color:#14263A;font-size:30px;line-height:1.2}}</style>'
            f"<main><h1>{titre}</h1>{s}</main></html>")

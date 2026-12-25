"""commun.py : ce que toutes les pages partagent (réglages, calculs en cache, formats français, graphiques).

Le moteur reste maritime_core.py et la configuration config.py : aucune formule du modèle n'est réécrite ici.
"""
import html
import json
import os
from datetime import datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config as cfg
import graphe as gr
from graphe import GrapheIncomplet, lire_fichiers, lire_graphe
from maintien_base import signe_de_vie
from maritime_core import load_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLEU, ORANGE = "#2a78d6", "#eb6834"                  # plan optimisé / horaire publié : partout, sans exception
ENCRE, GRIS, GRILLE, AXE = "#14263A", "#5B6B7D", "#E6EBF1", "#C3CCD6"
PLAN = alt.Scale(domain=["Horaire publié", "Plan optimisé"], range=[ORANGE, BLEU])
DEPART = datetime(2027, 11, 15, 17)                   # Gênes, lundi 15 novembre 2027, 17:00 (heure d'hiver)
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
VILLES = {"ITGOA": "Gênes", "ITNAP": "Naples", "ITPMO": "Palerme", "TNTUN": "La Goulette", "ESBCN": "Barcelone", "FRMRS": "Marseille",
          "ITCVV": "Civitavecchia", "ESPMI": "Palma"}
METEOS = {"data_moderee": "Modérée (30 septembre 2025)", "data_ete": "Été calme (12 juillet 2025)",
          "data_tempete": "Tempête (11 février 2026)", "novembre": "Un vrai départ de novembre…"}
EFFET_VAGUES = {False: "Toutes freinent comme de face (cas de base)", True: "Selon leur direction réelle"}
CARBURANTS = {"mgo": "Gazole marin (cas de base)", "hfo": "Fuel lourd avec épurateurs"}
P0 = cfg.PARAMS
DEFAUTS = dict(meteo=cfg.DEFAULT_SCENARIO, date_nov="2025-11-15", tol=2.0, carburant="mgo", prix_mgo=float(P0["price_mgo_eur_t"]),
               prix_hfo=float(P0["price_hfo_eur_t"]), co2=float(P0["co2_price_eur_t"]), ret_fin=int(P0["late_penalty_eur_h"]),
               ret_esc=int(P0["late_penalty_stop_eur_h"]), confort=int(P0["comfort_weight_eur"]), delta=float(P0["delta_hs_kn_per_m"]),
               expo=float(P0["speed_exponent"]), vagues=bool(P0["wave_direction"]), hs_mode=P0["hs_mode"], hs_fact=1.0)


# ------------------------------------------------------------------------------------------------ formats français
def fr(x, d=0, signe=False):
    """12345.6 -> '12 346' ; décimales à la virgule ; vrai signe moins."""
    if x is None or not np.isfinite(x):
        return "–"
    x = round(float(x), d) + 0.0
    s = f"{abs(x):,.{max(d, 0)}f}".replace(",", "\u202f").replace(".", ",")
    return ("−" if x < 0 else "+" if signe and x > 0 else "") + s


def heure(h, court=False):
    """Heures depuis le départ -> 'mardi 15:00'."""
    t = DEPART + timedelta(minutes=round(h * 60))
    j = JOURS[t.weekday()]
    return f"{j[:3] + '.' if court else j} {t:%H:%M}"


def duree(h):
    m = round(abs(h) * 60)
    return f"{m} min" if m < 60 else f"{m // 60} h" + (f" {m % 60:02d}" if m % 60 else "")


def etape(r, sep=" → "):
    return VILLES[r.from_port] + sep + VILLES[r.to_port]


def tableau(df, gauche=1):
    """Tableau HTML compact : les `gauche` premières colonnes à gauche, les nombres à droite."""
    al = lambda i: "left" if i < gauche else "right"
    th = "".join(f'<th style="text-align:{al(i)}">{html.escape(str(c))}</th>' for i, c in enumerate(df.columns))
    tr = "".join("<tr>" + "".join(f'<td style="text-align:{al(i)}">{html.escape(str(v))}</td>' for i, v in enumerate(r)) + "</tr>"
                 for r in df.itertuples(index=False))
    st.html(f'<div class="tw"><table class="tt"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>')


def grands(*paires):
    """Quelques grands chiffres, chacun avec son explication dessous."""
    st.html('<div class="gros">' + "".join(f"<div><b>{html.escape(a)}</b>{html.escape(b)}</div>" for a, b in paires) + "</div>")


def titre(t, sous=None):
    st.title(t)
    if sous:
        st.html(f'<p class="chapo">{sous}</p>')


# ------------------------------------------------------------------------------------------------ réglages
def _reset():
    for k, v in DEFAUTS.items():
        st.session_state[k] = v


def dates_novembre():
    return sorted((s for s in source().legs.scenario.unique() if not s.startswith("data_")), reverse=True)


# ------------------------------------------------------------------------------------------------ source des données : Neo4j, ou les fichiers en secours
@st.cache_resource
def fichiers():
    return lire_fichiers(ROOT, P0)


def source():
    """Données d'entrée de tous les calculs : le graphe Neo4j s'il est connecté et complet, sinon les fichiers."""
    return st.session_state.get("neo_donnees") or fichiers()


def connecter(uri, user, pwd):
    """Pilote Neo4j vérifié. Lève l'exception du pilote si la base ne répond pas."""
    from neo4j import GraphDatabase
    dr = GraphDatabase.driver(uri, auth=(user, pwd), notifications_min_severity="OFF", connection_timeout=5, max_transaction_retry_time=5,
                              liveness_check_timeout=30)       # une base en ligne ferme les connexions inactives
    try:
        dr.verify_connectivity()
    except Exception:
        dr.close()
        raise
    return dr


def charger(drv, wipe=False):
    """Écrit la croisière et ses plans dans la base. Rien n'est supprimé, sauf wipe=True."""
    import neo4j_results as nr
    d = gr.charger_projet(drv, ROOT, P0, cfg.NEO4J_DATABASE, wipe=wipe)
    nr.ecrire_plans(drv, d, cfg.NEO4J_DATABASE)
    return d


# Mode public : un seul pilote et une seule lecture par minute pour tous les visiteurs.
TYPES = {"Ship", "Route", "Port", "Leg", "WeatherZone", "RegulatoryZone", "Regulation", "Plan", "WeatherScenario"}


@st.cache_resource(show_spinner=False)
def _pilote(uri, user, pwd):
    return connecter(uri, user, pwd)


@st.cache_resource(ttl=60, show_spinner="Lecture du graphe Neo4j…")
def _instantane(uri, user, pwd):
    """(état, données, nombre de nœuds par type). L'échec est gardé aussi : une base en pause ne ralentit que le premier visiteur."""
    if not pwd:
        return "absente", None, {}
    try:
        drv = _pilote(uri, user, pwd)
        try:
            d = lire_graphe(drv, P0, cfg.NEO4J_DATABASE)
        except GrapheIncomplet:
            if set(gr.contenu(drv, cfg.NEO4J_DATABASE)) - TYPES:       # la base sert aussi à autre chose : on n'y touche pas
                raise
            d = charger(drv)
        signe_de_vie(drv, cfg.NEO4J_DATABASE)                           # chaque visite repousse aussi la pause de la base
        return "ok", d, gr.contenu(drv, cfg.NEO4J_DATABASE)
    except Exception as e:
        print(f"Neo4j indisponible : {type(e).__name__}: {e}")         # journal de l'hébergeur, jamais montré aux visiteurs
        return "vide" if isinstance(e, GrapheIncomplet) else "perdue", None, {}


@st.cache_resource(ttl=600, max_entries=200, show_spinner="Écriture dans Neo4j, puis relecture du graphe…")
def _essai(signature, modifs, _drv):
    with gr.essai(_drv, dict(modifs), cfg.NEO4J_DATABASE) as t:
        return lire_graphe(t, P0)


def relire_base():
    """Oublie la lecture en cache : le prochain affichage vérifie si la base répond."""
    _instantane.clear()


def _source_publique():
    ss = st.session_state
    ident = (cfg.NEO4J_URI, cfg.NEO4J_USER, cfg.NEO4J_PASSWORD)
    ss.setdefault("neo_modifs", {})
    ss.neo_etat, ss.neo_donnees, ss.neo_contenu = _instantane(*ident)
    ss.neo_driver = _pilote(*ident) if ss.neo_etat == "ok" else None
    if ss.neo_driver and ss.neo_modifs:
        try:
            ss.neo_donnees = _essai(ss.neo_donnees.signature, tuple(sorted(ss.neo_modifs.items())), ss.neo_driver)
        except Exception as e:
            print(f"Essai refusé : {type(e).__name__}: {e}")
            ss.neo_modifs = {}
            relire_base()
            st.toast("Neo4j n'a pas répondu à temps. Votre essai a été annulé, vous pouvez le refaire.", icon=":material/warning:")


def lire_source():
    """À chaque affichage : relit le graphe, pour que toute modification faite dans Neo4j se voie aussitôt.

    neo_etat : absente (jamais connectée), ok, vide (connectée, croisière absente ou incomplète), perdue (la connexion a échoué)."""
    if cfg.MODE_PUBLIC:
        return _source_publique()
    ss = st.session_state
    ss.neo_donnees = None
    if "neo_etat" not in ss:
        ss.neo_etat, ss.neo_erreur, ss.neo_driver = "absente", "", None
        if cfg.NEO4J_PASSWORD:                            # mot de passe dans .env : connexion automatique
            try:
                ss.neo_driver = connecter(cfg.NEO4J_URI, cfg.NEO4J_USER, cfg.NEO4J_PASSWORD)
            except Exception as e:
                ss.neo_etat, ss.neo_erreur = "perdue", f"{type(e).__name__}: {e}"
    if ss.neo_driver:
        try:
            ss.neo_donnees = lire_graphe(ss.neo_driver, P0, cfg.NEO4J_DATABASE)
            ss.neo_etat = "ok"
        except GrapheIncomplet as e:
            ss.neo_etat, ss.neo_erreur = "vide", str(e)
        except Exception as e:                            # base arrêtée entre-temps
            ss.neo_etat, ss.neo_erreur = "perdue", f"{type(e).__name__}: {e}"


def differe(n):
    return f"où {n} valeurs diffèrent" if n > 1 else "où une valeur diffère"


def etat_source():
    """L'état de la source, en haut de la barre latérale. Rend le texte du lien vers la page Neo4j, ou None."""
    sb, e = st.sidebar, st.session_state.neo_etat
    if e == "ok":
        n = len(source().ecarts(fichiers())) if source().signature != fichiers().signature else 0
        sb.badge("Neo4j connecté", icon=":material/hub:", color="green")
        if cfg.MODE_PUBLIC and st.session_state.neo_modifs:
            sb.caption(f"Votre essai est actif : {len(st.session_state.neo_modifs)} valeur(s) changée(s), pour vous seul.")
        else:
            sb.caption("Tous les calculs lisent le graphe." if not n else f"Tous les calculs lisent le graphe, {differe(n)} des fichiers du projet.")
        return None
    if cfg.MODE_PUBLIC:
        sb.badge("Neo4j ne répond pas : mode secours", icon=":material/warning:", color="orange")
        sb.caption("Les calculs utilisent les mêmes données, lues dans les fichiers du projet.")
        return None
    sb.badge({"vide": "Neo4j connecté, croisière à charger", "perdue": "Neo4j ne répond pas : mode secours"}.get(e, "Mode secours, sans Neo4j"), icon=":material/warning:", color="orange")
    sb.caption("Les calculs utilisent les fichiers du projet en attendant.")
    return {"vide": "Charger la croisière dans Neo4j", "perdue": "Rétablir la connexion"}.get(e, "Connecter Neo4j")


def date_fr(d):
    y, _, j = d.split("-")
    return f"{int(j)}{'er' if int(j) == 1 else ''} novembre {y}"


def curseur(ou, nom, lo, hi, pas, cle, gabarit, d=1, **k):
    """Curseur à valeurs fixes, avec la virgule décimale (st.slider n'affiche que le point)."""
    val = [round(lo + i * pas, 4) for i in range(round((hi - lo) / pas) + 1)]
    return ou.select_slider(nom, val, format_func=lambda x: gabarit.format(fr(x, d)), key=cle, **k)


def _carburant(c):
    """Toute la route est en zone ECA : seul le « carburant ECA » du modèle compte, on lui donne le prix et le CO2 du carburant choisi."""
    return dict(price_mgo_eur_t=float(st.session_state.get("prix_" + c, DEFAUTS["prix_" + c])), co2_factor_mgo=P0["co2_factor_" + c])


def reglages(relire=True):
    """Barre latérale. Rend le contexte : tout ce dont une page a besoin pour calculer."""
    ss = st.session_state
    if relire:
        lire_source()
    for k, v in DEFAUTS.items():
        ss.setdefault(k, v)
    sb = st.sidebar
    sb.selectbox("Mer rencontrée", list(METEOS), format_func=METEOS.get, key="meteo",
                 help="Houle réelle mesurée après coup (réanalyse ERA5). La croisière étudiée part le 15 novembre 2027.")
    if ss.meteo == "novembre":
        sb.selectbox("Date du départ rejoué", dates_novembre(), format_func=date_fr, key="date_nov")
    curseur(sb, "Tolérance d'arrivée", 0.0, 4.0, 0.5, "tol", "± {} h",
              help="Écart accepté avec l'horaire publié à chaque escale. C'est une hypothèse, et celle qui compte le plus.")
    sb.radio("Carburant", list(CARBURANTS), format_func=CARBURANTS.get, key="carburant",
             help="Le navire a des épurateurs depuis 2017 : le fuel lourd est admis en zone ECA par équivalence.")
    sb.radio("Effet des vagues sur la vitesse", list(EFFET_VAGUES), format_func=EFFET_VAGUES.get, key="vagues",
             help="Des vagues de face freinent plus que des vagues arrière. Le cas de base est prudent : il compte toutes les vagues comme venant de face.")
    with sb.expander("Réglages avancés"):
        if ss.carburant == "mgo":
            st.number_input("Prix du gazole marin (EUR/t)", 300.0, 2000.0, step=25.0, key="prix_mgo")
        else:
            st.number_input("Prix du fuel lourd (EUR/t)", 200.0, 2000.0, step=25.0, key="prix_hfo")
        st.number_input("Quota CO₂ (EUR/t)", 0.0, 500.0, step=10.0, key="co2")
        st.slider("Pénalité de retard aux escales (EUR/h)", 0, 20000, step=500, key="ret_esc")
        st.slider("Pénalité de retard à l'arrivée finale (EUR/h)", 0, 20000, step=500, key="ret_fin")
        st.slider("Poids du confort (EUR/m²·h)", 0, 5000, step=100, key="confort",
                  help="Vers 3 000, la route côtière Barcelone → Marseille devient préférable en météo modérée.")
        curseur(st, "Vitesse perdue par mètre de vagues", 0.0, 1.5, 0.25, "delta", "{} nœud", d=2)
        curseur(st, "Exposant de la loi de puissance", 3.0, 3.5, 0.25, "expo", "{}", d=2)
        st.radio("Hauteur de vagues d'une étape", ["max", "mean"], key="hs_mode", horizontal=True,
                 format_func={"max": "Maximum", "mean": "Moyenne"}.get)
        curseur(st, "Multiplier la hauteur des vagues par", 0.0, 2.0, 0.1, "hs_fact", "{}")
    modifs = [k for k, v in DEFAUTS.items() if ss[k] != v and not (k == "date_nov" and ss.meteo != "novembre")
              and not (k in ("prix_mgo", "prix_hfo") and k[5:] != ss.carburant)]
    sb.button("Revenir au cas de base", on_click=_reset, disabled=not modifs, width="stretch", icon=":material/restart_alt:")
    sb.caption(("Cas de base : les chiffres du rapport." if source().signature == fichiers().signature else "Réglages de base, avec les valeurs modifiées dans le graphe.") if not modifs else f"{len(modifs)} réglage(s) modifié(s) : les chiffres diffèrent du rapport.")
    p = dict(P0)
    p.update(co2_price_eur_t=ss.co2, late_penalty_eur_h=ss.ret_fin, late_penalty_stop_eur_h=ss.ret_esc, comfort_weight_eur=ss.confort,
             delta_hs_kn_per_m=ss.delta, speed_exponent=ss.expo, hs_mode=ss.hs_mode, wave_direction=ss.vagues, price_mgo_eur_t=ss.prix_mgo)
    p.update(_carburant(ss.carburant))
    scn = f"nov:{ss.date_nov}" if ss.meteo == "novembre" else ss.meteo
    return Contexte(scn, p, float(ss.hs_fact), float(ss.tol), [k for k in modifs if k not in ("meteo", "date_nov")])


class Contexte:
    def __init__(self, scn, params, hs_fact, tol, modifs):
        self.scn, self.params, self.hs_fact, self.tol, self.modifs = scn, params, hs_fact, tol, modifs
        self.pj = json.dumps(params, sort_keys=True)
        self.base = not modifs and source().signature == fichiers().signature      # les résultats déjà calculés du rapport s'appliquent

    @property
    def scenario(self):
        return _scenario(self.scn)

    @property
    def nom(self):
        return f"départ du {date_fr(self.scn[4:])}" if self.scn.startswith("nov:") else METEOS[self.scn][0].lower() + METEOS[self.scn][1:]

    def problem(self):
        return probleme(self.scn, self.params, self.hs_fact, self.tol)

    def resoudre(self, scn=None, tol=None, **modif):
        pj = json.dumps({**self.params, **modif}, sort_keys=True) if modif else self.pj
        return resoudre(scn or self.scn, pj, self.hs_fact, self.tol if tol is None else tol)

    def avec_carburant(self, c):
        return self.resoudre(**_carburant(c))

    def exiger(self):
        """(référence, optimum) ou un message clair et l'arrêt de la page."""
        refus = source().ports_refuses(self.params)
        if refus:
            st.error("Le navire ne peut pas entrer dans : " + ", ".join(VILLES[c] for c in refus) + ". Sa longueur ou son tirant d'eau dépasse la limite du port.", icon=":material/block:")
            st.markdown("Cette limite vient du graphe. Pour revenir en arrière, ouvrez la page **Graphe Neo4j** et remettez les valeurs du projet.")
            st.stop()
        r = self.resoudre()
        if r is None:
            st.error("Aucun plan ne respecte à la fois les horaires et la vitesse maximale avec ces réglages.", icon=":material/block:")
            st.markdown("Essayez une tolérance plus large, des vagues moins hautes ou une perte de vitesse plus faible, "
                        "ou cliquez sur **Revenir au cas de base** dans la barre latérale.")
            st.stop()
        return r


@st.cache_data
def donnees(folder):
    return load_data(os.path.join(ROOT, folder))


def _scenario(scn):
    return scn[4:] if scn.startswith("nov:") else scn


def probleme(scn, p, hs_fact, tol):
    return source().probleme(_scenario(scn), p, tol, hs_fact)


def resoudre(scn, pj, hs_fact, tol):
    """Horaire publié et optimum exact. None si aucun plan n'est réalisable. En cache tant que les données de la source ne changent pas."""
    return _resoudre(source().signature, scn, pj, hs_fact, tol)


@st.cache_data(show_spinner=False, max_entries=600)
def _resoudre(signature, scn, pj, hs_fact, tol):
    P = probleme(scn, json.loads(pj), hs_fact, tol)
    try:
        for i in range(1, P.n + 1):                   # la houle peut rendre la vitesse maximale inférieure à la minimale
            if all(a > b for a, b in (P.bounds(r) for _, r in P.variants[i].iterrows())):
                return None
        ref, opt = P.baseline(), P.solve_enumerate()
    except ValueError:
        return None
    if opt is None or P.check_plan(opt[0], opt[1]):
        return None
    return tuple(bilan(P, *x) for x in (ref, opt))


def bilan(P, choix, t, tot, df):
    """Un plan sous une forme simple : totaux en euros réels (carburant, quotas) séparés des pénalités de l'objectif."""
    df = df.copy()
    df["ets_eur"] = [P.p["co2_price_eur_t"] * float(P.row(r.leg_no, r.variant).ets_share) * r.co2_t for r in df.itertuples()]
    late = df.late_h.values
    return dict(choix=list(choix), t=[float(x) for x in t], df=df, fuel=tot["fuel_t"], co2=tot["co2_t"], carburant_eur=tot["cost_eur"],
                ets_eur=df.ets_eur.sum(), argent=tot["cost_eur"] + df.ets_eur.sum(), inconfort=tot["discomfort"],
                inconfort_eur=P.p["comfort_weight_eur"] * tot["discomfort"],
                retard_eur=P.p["late_penalty_eur_h"] * late[-1] + P.p["late_penalty_stop_eur_h"] * late[:-1].sum(),
                objectif=tot["objective_eur"], arrivees=[0.0] + [float(x) for x in df.arrival_h], fin=tot["duration_h"])


def valeur_heure(P, b):
    """Euros économisés si chaque étape durait une heure de plus (dérivée du coût, retards non compris)."""
    e = 0.01
    f = lambda i, t: P.leg_objective(P.row(i, b["choix"][i - 1]), t)
    return [-(f(i, t + e) - f(i, t - e)) / (2 * e) for i, t in enumerate(b["t"], 1)]


def gain(ref, opt, k):
    return 100 * (1 - opt[k] / ref[k]) if ref[k] else 0.0


# ------------------------------------------------------------------------------------------------ graphiques
VIRGULE = "replace(replace(datum.label, ',', '\u202f'), '.', ',')"


def axe(t, **k):
    return alt.Axis(title=t, labelExpr=VIRGULE, gridColor=GRILLE, domainColor=AXE, tickColor=AXE, labelColor=GRIS, titleColor=GRIS,
                    titleFontWeight="normal", labelFontSize=12, titleFontSize=12, **k)


def axe_nom(**k):
    return alt.Axis(title=None, labelAngle=0, domainColor=AXE, ticks=False, labelColor=ENCRE, labelFontSize=12, labelLimit=220, **k)


def montrer(ch, h=280):
    st.altair_chart(ch.properties(height=h).configure_view(strokeWidth=0).configure_legend(labelColor=ENCRE, labelFontSize=13, title=None,
                    orient="top", symbolType="square"), width="stretch")


def repere(v, texte, axe_="y"):
    """Ligne de référence pointillée, nommée."""
    d = pd.DataFrame({"v": [v], "t": [texte]})
    b = alt.Chart(d)
    if axe_ == "y":
        return b.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=GRIS).encode(y="v:Q") \
            + b.mark_text(align="right", dy=-7, color=GRIS, fontSize=12).encode(y="v:Q", x=alt.value("width"), text="t")
    return b.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=GRIS).encode(x="v:Q") \
        + b.mark_text(align="left", dx=6, color=GRIS, fontSize=12).encode(x="v:Q", y=alt.value(8), text="t")


CSS = f"""<style>
.block-container {{ padding-top: 3.2rem; max-width: 1280px; }}
h1 {{ font-size: 2.1rem !important; line-height: 1.2 !important; letter-spacing: -.01em; padding-bottom: .2rem !important; text-wrap: balance; }}
h3 {{ padding-top: 1rem !important; font-size: 1.4rem !important; text-wrap: balance; }}
.chapo {{ font-size: 1.1rem; color: {GRIS}; max-width: 75ch; margin: 0 0 .6rem; line-height: 1.5; }}
.chapo b {{ color: {ENCRE}; font-weight: 600; }}
.tw {{ overflow-x: auto; }}
.tt {{ width: 100%; border-collapse: collapse; font-size: .93rem; font-variant-numeric: tabular-nums; }}
.tt th {{ font-weight: 500; color: {GRIS}; border-bottom: 1px solid {AXE}; padding: 6px 12px 6px 0; white-space: nowrap; }}
.tt td {{ border-bottom: 1px solid {GRILLE}; padding: 8px 12px 8px 0; }}
.gros {{ display: flex; flex-wrap: wrap; gap: 1.2rem 3rem; margin: .4rem 0 .6rem; }}
.gros div {{ color: {GRIS}; }} .gros b {{ display: block; font-size: 2.1rem; line-height: 1.2; font-weight: 600; color: {ENCRE}; letter-spacing: -.01em; }}
</style>"""

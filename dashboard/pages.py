"""pages.py : les pages du tableau de bord. Chaque fonction reçoit le contexte (réglages de la barre latérale)."""
import itertools
import os
from contextlib import nullcontext

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config as cfg
from dashboard.commun import (AXE, BLEU, charger, connecter, curseur, fichiers, relire_base, source, ENCRE, GRILLE, GRIS, ORANGE, METEOS, PLAN, ROOT, VILLES, axe, axe_nom, bilan, date_fr, donnees, duree,
                              etape, fr, gain, grands, heure, montrer, repere, resoudre, tableau, titre, valeur_heure)
from dashboard.croisiere import afficher, fichier, page
import graphe as gr
from maritime_core import CYPHER_ITIN, CYPHER_LEGS_METEO, CYPHER_PORTS, CYPHER_REGS_FOR_LEG, Backend, check_data, pareto_front, solve_robust_exact

lire = lambda f: pd.read_csv(os.path.join(ROOT, "outputs", f))


# ================================================================================================================ SYNTHÈSE
def _puissance(P):
    return "le cube" if P.nexp == 3 else f"la puissance {fr(P.nexp, 2)}"


def _eco(ref, opt):
    eco = ref["df"].fuel_t.values - opt["df"].fuel_t.values
    df = pd.DataFrame(dict(e=[etape(r) for r in opt["df"].itertuples()], v=eco, txt=[fr(x, 1, True) + " t" for x in eco]))
    base = alt.Chart(df).encode(x=alt.X("e:N", sort=list(df.e), axis=axe_nom(labelExpr="split(datum.label, ' → ')")),
                                tooltip=[alt.Tooltip("e", title="Étape"), alt.Tooltip("txt", title="Économie")])
    y = alt.Y("v:Q", axis=axe("Carburant économisé (t)", tickCount=5), scale=alt.Scale(domain=[min(0, eco.min() * 1.4 - .5), max(1.0, eco.max()) * 1.15]))
    return base.mark_bar(size=22, cornerRadiusEnd=4, color=BLEU).encode(y=y) \
        + base.transform_filter("datum.v>=0").mark_text(dy=-9, color=ENCRE, fontSize=12).encode(y=y, text="txt") \
        + base.transform_filter("datum.v<0").mark_text(dy=11, color=ENCRE, fontSize=12).encode(y=y, text="txt")


def _marginal(P, ref, opt):
    L = [dict(e=etape(r), plan=n, v=v, txt=fr(v) + " €") for n, b in (("Horaire publié", ref), ("Plan optimisé", opt))
         for r, v in zip(b["df"].itertuples(), valeur_heure(P, b))]
    ordre = [etape(r) for r in opt["df"].itertuples()]
    return alt.Chart(pd.DataFrame(L)).mark_bar(size=16, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("e:N", sort=ordre, axis=axe_nom(labelExpr="split(datum.label, ' → ')")), xOffset=alt.XOffset("plan:N", sort=list(PLAN.domain)),
        y=alt.Y("v:Q", axis=axe("Économie pour une heure de plus (€)", tickCount=5)), color=alt.Color("plan:N", scale=PLAN),
        tooltip=[alt.Tooltip("e", title="Étape"), alt.Tooltip("plan", title="Plan"), alt.Tooltip("txt", title="Une heure de plus économise")])


def synthese(ctx):
    ref, opt = ctx.exiger()
    P = ctx.problem()
    dt, g = ref["fuel"] - opt["fuel"], gain(ref, opt, "fuel")
    if dt > 0.5:
        t = f"Le plan optimisé économise {fr(dt)} tonnes de carburant, soit {fr(g, 1)} %"
    elif dt < -0.5:
        but = "pour un voyage plus confortable" if opt["inconfort"] < .98 * ref["inconfort"] else "pour arriver moins en retard" if opt["retard_eur"] < ref["retard_eur"] else "mais coûte moins au total"
        t = f"Le plan optimisé brûle {fr(-dt)} tonnes de plus, {but}"
    else:
        t = "Avec ces réglages, l'horaire publié est déjà presque optimal"
    eco = ref["df"].fuel_t.values - opt["df"].fuel_t.values
    k = int(np.argmax(eco)); r = opt["df"].iloc[k]
    titre(t, f"Croisière MSC Fantasia, 7 nuits au départ de Gênes, le 15 novembre 2027. Mer rencontrée : {ctx.nom}. "
          + ("<b>Données lues dans le graphe Neo4j.</b>" if source().origine == "neo4j" else "Données lues dans les fichiers du projet, sans Neo4j."))
    ec = opt["fin"] - P.planned_arr[-1]
    e_ = lambda k, u: f"{fr(abs(opt[k] - ref[k]))} {u} de {'moins' if opt[k] <= ref[k] else 'plus'}"
    s = page(P, ref, opt, [("Carburant", f"{fr(opt['fuel'])} t", e_("fuel", "t")), ("Carburant et quotas CO₂", f"{fr(opt['argent'])} €", e_("argent", "€")),
                           ("CO₂ émis", f"{fr(opt['co2'])} t", e_("co2", "t")),
                           ("Retour à Gênes", heure(opt["fin"], True), f"{duree(ec)} {'après' if ec > 0 else 'avant'} l'heure publiée" if abs(ec) > 0.02 else "à l'heure publiée")])
    afficher(s)
    st.download_button("Télécharger cette vue animée (s'ouvre sans Python ni Internet)", fichier(s, t).encode("utf-8"), "croisiere_optimisee.html", "text/html",
                       icon=":material/download:", type="tertiary")

    a, b = st.columns(2, gap="large")
    vh = valeur_heure(P, ref)
    with a:
        st.subheader("Où se gagne le carburant")
        montrer(_eco(ref, opt))
        if dt > 0.5 and eco[k] > 1:
            st.markdown(f"Le navire fait **{etape(r)}** à {fr(r.v_sog_kn, 1)} nœuds au lieu de {fr(ref['df'].v_sog_kn.iloc[k], 1)}. "
                        f"La consommation de propulsion augmente comme {_puissance(P)} de la vitesse : ralentir l'étape la plus rapide rapporte plus que tout le reste.")
    with b:
        st.subheader("Pourquoi là : le prix d'une heure")
        montrer(_marginal(P, ref, opt))
        i, j = int(np.argmax(vh)), int(np.argmin(vh))
        st.markdown(f"Dans l'horaire publié, une heure de plus vaut **{fr(vh[i])} €** sur {etape(ref['df'].iloc[i])} et {fr(vh[j])} € sur {etape(ref['df'].iloc[j])}. "
                    "L'optimiseur déplace le temps vers les étapes où il vaut le plus, jusqu'à l'équilibre ou jusqu'à la limite de tolérance.")
    st.subheader("Ce qu'il faut retenir")
    z = ctx.resoudre(tol=0.0)
    nv = lire("novembre_departs.csv")
    di = lire("novembre_direction.csv").query("modele == 'direction'").gain_fuel_pct
    m = st.columns(3, gap="large")
    m[0].markdown("**Le gain vient de la souplesse d'horaire.** "
                  + (f"Sans aucune tolérance à l'arrivée, le gain sur le coût total passe de {fr(gain(ref, opt, 'objectif'), 1)} % à {fr(gain(*z, 'objectif'), 1)} %. "
                     if z and ctx.tol > 0 else "") + "La page Souplesse chiffre chaque heure et chaque escale.")
    m[1].markdown(f"**Il tient sur 100 vrais départs de novembre.** Avec les réglages de base, l'économie médiane est de {fr(nv.gain_fuel_pct.median(), 1)} %. "
                  f"Avec la direction réelle des vagues, elle est de {fr(di.median(), 1)} %.")
    m[2].markdown("**C'est un ordre de grandeur, pas une mesure.** Sans relevés de consommation du navire, on ne peut pas prouver que l'économie se réaliserait en mer. "
                  "La page Sensibilités teste les hypothèses.")


# ================================================================================================================ SOUPLESSE
PRATIQUE = """
- **Norwegian Encore, début 2024** : horaires d'escale décalés de 15 minutes à 2 heures. La compagnie écrit qu'elle optimise ses itinéraires « for fuel efficiencies ». [CruiseHive](https://www.cruisehive.com/multiple-itineraries-changed-for-norwegian-cruise-line-ship/117400)
- **Norwegian Getaway, janvier 2023** : départ de San Juan avancé d'une heure, au nom d'horaires d'arrivée et de départ optimisés. [CruiseHive](https://www.cruisehive.com/norwegian-ship-makes-another-itinerary-change-for-sustainability/91881)
- **Recherche** : Wang et al. (2017) optimisent les heures d'arrivée et de départ d'une croisière en tenant compte du carburant. [IISE Transactions, 49(6)](https://doi.org/10.1080/24725854.2017.1299954)
"""


@st.cache_data(show_spinner=False, max_entries=60)
def _souplesse(signature, scn, pj, hs, T):
    """Coût optimal selon l'endroit où l'on accorde ± T heures : nulle part, une escale, deux escales, partout."""
    cout = lambda S: (lambda r: r and r[1]["objectif"])(resoudre(scn, pj, hs, tuple(T if i in S else 0.0 for i in range(6))))
    c0 = cout(())
    if c0 is None:
        return None
    v = {S: c0 - x for S in [(i,) for i in range(6)] + list(itertools.combinations(range(6), 2)) + [tuple(range(6))] if (x := cout(S)) is not None}
    return c0, v


def souplesse(ctx):
    ctx.exiger()
    P = ctx.problem()
    ports = [VILLES[c] for c in P.itin.locode[1:]]
    ports[-1] += " (retour)"
    with st.spinner("Calcul de la valeur de chaque heure et de chaque escale…"):
        co = [(h, ctx.resoudre(tol=float(h))) for h in range(5)]
        T = ctx.tol or 2.0
        so = _souplesse(source().signature, ctx.scn, ctx.pj, ctx.hs_fact, T)
    ok = [(h, r[1]["objectif"]) for h, r in co if r]
    if len(ok) < 5 or so is None:
        titre("Ce que vaut la souplesse d'horaire")
        st.info("Sans tolérance d'arrivée, aucun plan n'est possible avec ces réglages. Essayez une mer moins forte pour chiffrer la valeur de chaque heure.", icon=":material/info:")
        return
    marg = [ok[i][1] - ok[i + 1][1] for i in range(4)]
    c0, v = so
    tout = v[tuple(range(6))]
    paire = max((S for S in v if len(S) == 2), key=v.get)
    titre(f"La première heure de souplesse vaut environ {fr(marg[0], -2)} €",
          "Plutôt que de supposer une tolérance, on chiffre ce qu'elle rapporte : de combien baisse le coût total si le navire peut arriver un peu plus tôt ou plus tard que prévu.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Chaque heure en plus rapporte un peu moins")
        noms = ["± 0 à 1 h", "± 1 à 2 h", "± 2 à 3 h", "± 3 à 4 h"]
        d = pd.DataFrame(dict(n=noms, v=marg, t=[fr(x) + " €" for x in marg]))
        X, Y = alt.X("n:N", sort=noms, axis=axe_nom()), alt.Y("v:Q", axis=axe("Coût total évité (€)", tickCount=5))
        B = alt.Chart(d).encode(x=X, y=Y, tooltip=[alt.Tooltip("n", title="Tolérance"), alt.Tooltip("t", title="Coût évité")])
        montrer(B.mark_bar(size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=BLEU) + B.mark_text(dy=-9, color=ENCRE, fontSize=12).encode(text="t"))
        r0 = co[0][1][1]
        st.caption(f"Même tolérance à toutes les escales. Le coût total compte aussi la pénalité de retard, fictive : sans tolérance, le meilleur plan accepte "
                   f"{duree(r0['df'].late_h.sum())} de retard cumulé et paie {fr(r0['retard_eur'])} € de pénalité.")
    with b:
        st.subheader("Deux escales suffisent presque" if v[paire] > .7 * tout else "Toutes les escales ne se valent pas")
        d = pd.DataFrame(dict(n=ports, v=[v.get((i,), 0.0) for i in range(6)])); d["t"] = [fr(x) + " €" for x in d.v]
        Y, X = alt.Y("n:N", sort=ports, axis=axe_nom()), alt.X("v:Q", axis=axe("Coût total évité (€)", tickCount=5), scale=alt.Scale(domain=[0, max(d.v.max() * 1.2, 1)]))
        B = alt.Chart(d).encode(x=X, y=Y, tooltip=[alt.Tooltip("n", title="Escale"), alt.Tooltip("t", title="Coût évité")])
        montrer(B.mark_bar(size=18, cornerRadiusEnd=4, color=BLEU) + B.mark_text(dx=6, align="left", color=ENCRE, fontSize=12).encode(text="t"))
        if tout > 1:
            st.caption(f"± {fr(T, 1)} h à une seule escale, aucune tolérance ailleurs. Avec {ports[paire[0]]} et {ports[paire[1]]} ensemble : "
                       f"{fr(v[paire])} €, soit {fr(100 * v[paire] / tout)} % de ce que rapporte la même souplesse partout.")

    st.subheader("Négociez vos escales")
    st.markdown("Choisissez la souplesse obtenue à chaque escale. Le plan est recalculé aussitôt.")
    g, dr = st.columns([2, 3], gap="large")
    with g:
        for i in range(6):
            st.session_state.setdefault(f"nego_{i}", 2.0 if i in paire else 0.0)
        tol = tuple(curseur(st, p, 0.0, 4.0, 0.5, f"nego_{i}", "± {} h") for i, p in enumerate(ports))
    r = resoudre(ctx.scn, ctx.pj, ctx.hs_fact, tol)
    with dr:
        if r is None:
            st.error("Aucun plan possible avec ces fenêtres.", icon=":material/block:")
        else:
            grands((f"{fr(c0 - r[1]['objectif'])} €", "de coût évité par cette souplesse"), (f"{fr(r[0]['fuel'] - r[1]['fuel'], 1)} t", "de carburant en moins que l'horaire publié"),
                   (f"{fr(100 * (c0 - r[1]['objectif']) / tout) if tout > 1 else '–'} %", f"de ce que rapporterait ± {fr(T, 1)} h partout"))
            L = []
            for j in range(1, P.n + 1):
                e = r[1]["arrivees"][j] - P.planned_arr[j]
                L.append({"Escale": ports[j - 1], "Heure publiée": heure(P.planned_arr[j]), "Arrivée à demander": heure(r[1]["arrivees"][j]),
                          "Décalage": "aucun" if abs(e) < .009 else duree(e) + (" plus tard" if e > 0 else " plus tôt")})
            tableau(pd.DataFrame(L))
            st.caption("La durée des escales ne change pas : si le navire arrive plus tard, il repart plus tard.")

    st.subheader("Est-ce réaliste ?")
    st.markdown("Des compagnies décalent déjà leurs horaires d'escale pour économiser du carburant :" + PRATIQUE +
                "\nCes exemples rendent un décalage d'une à deux heures plausible s'il est annoncé à l'avance. **Aucun ne prouve que MSC ou ces ports l'accepteraient.** "
                "La tolérance de ± 2 h du cas de base reste donc une hypothèse, et cette page montre ce qu'elle change.")


# ================================================================================================================ CARBURANTS
def carburants(ctx):
    ctx.exiger()
    m, h = ctx.avec_carburant("mgo"), ctx.avec_carburant("hfo")
    baisse = 100 * (1 - h[1]["argent"] / m[1]["argent"])
    dv = float(np.abs(m[1]["df"].v_sog_kn.values - h[1]["df"].v_sog_kn.values).max()) if m[1]["choix"] == h[1]["choix"] else None
    titre(f"Le fuel lourd change la facture ({fr(-baisse, 0, True)} %), {'presque pas le plan' if dv is not None and dv < .35 else 'et un peu le plan'}",
          "Le gazole marin est le cas de base. Le fuel lourd avec épurateurs est montré en comparaison, avec les mêmes horaires et la même mer.")
    d = pd.DataFrame([dict(c=n, plan=p, v=b["argent"] / 1000, t=fr(b["argent"]) + " €") for n, x in (("Gazole marin", m), ("Fuel lourd et épurateurs", h))
                      for p, b in zip(PLAN.domain, x)])
    a, b = st.columns([2, 3], gap="large")
    with a:
        st.subheader("Carburant et quotas CO₂")
        B = alt.Chart(d).encode(x=alt.X("c:N", sort=["Gazole marin"], axis=axe_nom()), xOffset=alt.XOffset("plan:N", sort=list(PLAN.domain)), y=alt.Y("v:Q", axis=axe("Milliers d'euros", tickCount=5)),
                                tooltip=[alt.Tooltip("c", title="Carburant"), alt.Tooltip("plan", title="Plan"), alt.Tooltip("t", title="Dépense")])
        montrer(B.mark_bar(size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(color=alt.Color("plan:N", scale=PLAN)), 300)
    with b:
        st.subheader("Côte à côte")
        p = [ctx.params | x for x in (dict(price_mgo_eur_t=st.session_state.prix_mgo), dict(price_mgo_eur_t=st.session_state.prix_hfo))]
        L = [("Prix (€/t)", *[fr(x["price_mgo_eur_t"]) for x in p]), ("Dépense du plan publié (€)", fr(m[0]["argent"]), fr(h[0]["argent"])),
             ("Dépense du plan optimisé (€)", fr(m[1]["argent"]), fr(h[1]["argent"])), ("Économie grâce au plan (€)", fr(m[0]["argent"] - m[1]["argent"]), fr(h[0]["argent"] - h[1]["argent"])),
             ("Économie de carburant (%)", fr(gain(*m, "fuel"), 2), fr(gain(*h, "fuel"), 2)), ("CO₂ émis, plan optimisé (t)", fr(m[1]["co2"]), fr(h[1]["co2"]))]
        L += [(f"Vitesse {etape(r)} (nœuds)", fr(r.v_sog_kn, 1), fr(q.v_sog_kn, 1)) for r, q in zip(m[1]["df"].itertuples(), h[1]["df"].itertuples())]
        tableau(pd.DataFrame(L, columns=["", "Gazole marin", "Fuel lourd et épurateurs"]))
    st.subheader("Comment lire cette comparaison")
    x, y, z = st.columns(3, gap="large")
    x.markdown("**Le plan ne dépend presque pas du prix.** Un carburant moins cher réduit la facture des deux plans dans la même proportion. L'économie en pourcentage reste celle de l'optimisation.")
    k = 42.7 / 40.2
    y.markdown(f"**L'écart est un peu surestimé.** Le modèle compte les mêmes tonnes pour les deux carburants. Or le fuel lourd contient moins d'énergie (40,2 contre 42,7 MJ/kg) : "
               f"il en faudrait environ {fr(100 * (k - 1))} % de plus, et la baisse serait d'environ {fr(100 * (1 - k * h[1]['argent'] / m[1]['argent']))} % au lieu de {fr(baisse)} %.")
    z.markdown("**Pourquoi garder le gazole en cas de base.** Le navire a des épurateurs depuis 2017, mais on n'a pas vérifié ce qu'il brûle vraiment, "
               "ni si chaque port de la croisière accepte les rejets d'épurateurs. Le gazole est utilisable partout.")


# ================================================================================================================ PLAN
def plan(ctx):
    ref, opt = ctx.exiger()
    P = ctx.problem()
    titre("Le plan de navigation, étape par étape", "Quand partir, à quelle vitesse, par quelle route, et avec quelle marge à chaque escale.")
    d = opt["df"]
    tableau(pd.DataFrame(dict(
        Étape=[etape(r) + (" (côtière)" if r.variant == "alt" else "") for r in d.itertuples()],
        Départ=[heure(r.arrival_h - r.time_h) for r in d.itertuples()], Arrivée=[heure(r.arrival_h) for r in d.itertuples()],
        Durée=[duree(x) for x in d.time_h], Milles=[fr(x) for x in d.distance_nm], Nœuds=[fr(x, 1) for x in d.v_sog_kn],
        **{"Vagues (m)": [fr(x, 1) for x in d.hs_m], "Carburant (t)": [fr(x, 1) for x in d.fuel_t], "CO₂ (t)": [fr(x) for x in d.co2_t]})), 3)
    drv = st.session_state.get("neo_driver") if source().origine == "neo4j" and not cfg.MODE_PUBLIC else None
    exp = d.drop(columns=["prop_fuel_t", "hotel_fuel_t"]).round(3)
    u, w_ = st.columns([1, 3])
    if drv and w_.button("Enregistrer ce plan dans Neo4j", icon=":material/hub:", help="Écrit un nœud Plan relié à la croisière, à la météo et aux étapes empruntées."):
        import neo4j_results as nr
        m = {k: opt[c] for k, c in (("fuel_t", "fuel"), ("co2_t", "co2"), ("cost_eur", "carburant_eur"), ("objective_eur", "objectif"), ("discomfort", "inconfort"), ("duration_h", "fin"))}
        pid, props, rows = nr.plan_payload(ctx.scenario, "tableau de bord", {**m, "late_h": d.late_h.iloc[-1]}, d, ref["fuel"])
        nr.save_plan(drv, pid, {**props, "tolerance_h": ctx.tol, "fuel": st.session_state.carburant}, rows, ctx.params["route_id"], cfg.NEO4J_DATABASE)
        st.success("Plan enregistré. Il est visible dans la page Graphe Neo4j, question « Quels plans sont enregistrés ? ».", icon=":material/check_circle:")
    u.download_button("Télécharger le plan (CSV)", exp.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), "plan_optimise.csv", "text/csv",
                       icon=":material/download:")

    st.subheader("L'optimiseur utilise la tolérance pour ralentir")
    ports = [f"{VILLES[c]}" + (" (retour)" if i == P.n else "") for i, c in enumerate(P.itin.locode) if i]
    w = pd.DataFrame(dict(p=ports, lo=[P.earliest[j] - P.planned_arr[j] for j in range(1, P.n + 1)], hi=[P.latest[j] - P.planned_arr[j] for j in range(1, P.n + 1)]))
    pts = pd.DataFrame([dict(p=ports[j - 1], plan=n, e=b["arrivees"][j] - P.planned_arr[j], h=heure(b["arrivees"][j]),
                             t=("à l'heure" if abs(b["arrivees"][j] - P.planned_arr[j]) < .009 else duree(b["arrivees"][j] - P.planned_arr[j]) + (" après" if b["arrivees"][j] > P.planned_arr[j] else " avant")))
                        for n, b in (("Horaire publié", ref), ("Plan optimisé", opt)) for j in range(1, P.n + 1)])
    y = alt.Y("p:N", sort=ports, axis=axe_nom())
    lim = max(2.5, ctx.tol + .5, pts.e.abs().max() + .4)
    ch = alt.Chart(w).mark_bar(size=16, cornerRadius=8, color="#DDE6F0").encode(y=y, x=alt.X("lo:Q", axis=axe("Écart avec l'heure publiée (heures)", tickMinStep=1, tickCount=8), scale=alt.Scale(domain=[-lim, lim])), x2="hi:Q") \
        + alt.Chart(pts).mark_point(size=130, filled=True, stroke="white", strokeWidth=2, opacity=1).encode(
            y=y, x="e:Q", color=alt.Color("plan:N", scale=PLAN, legend=alt.Legend(symbolType="circle")),
            tooltip=[alt.Tooltip("p", title="Escale"), alt.Tooltip("plan", title="Plan"), alt.Tooltip("h", title="Arrivée"), alt.Tooltip("t", title="Écart")])
    montrer(ch, 270)
    st.caption(f"Bande grise : arrivées acceptées (± {fr(ctx.tol, 1)} h). À droite de zéro, le navire arrive après l'heure publiée.")

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Pourquoi ralentir paie")
        v = np.linspace(float(P.ship.v_min_kn), float(P.ship.v_max_kn), 60)
        cons = pd.DataFrame(dict(v=v, c=(P.kappa * v ** P.nexp + P.hotel_t_h) * 24))
        op = pd.DataFrame([dict(plan=n, v=r.v_water_kn, c=(P.kappa * r.v_water_kn ** P.nexp + P.hotel_t_h) * 24, e=etape(r), t=f"{fr(r.v_water_kn, 1)} nœuds")
                           for n, x in (("Horaire publié", ref), ("Plan optimisé", opt)) for r in x["df"].itertuples()])
        op["tc"] = [fr(x) + " t/jour" for x in op.c]
        X = alt.X("v:Q", axis=axe("Vitesse dans l'eau (nœuds)"), scale=alt.Scale(domain=[8, max(18, op.v.max())], nice=False))
        Y = alt.Y("c:Q", axis=axe("Consommation (t/jour)", tickCount=5))
        montrer(alt.Chart(cons).mark_line(strokeWidth=2, color=GRIS).encode(x=X, y=Y)
                + alt.Chart(op).mark_point(size=90, filled=True, stroke="white", strokeWidth=2, opacity=1).encode(
                    x=X, y=Y, color=alt.Color("plan:N", scale=PLAN, legend=alt.Legend(symbolType="circle")),
                    tooltip=[alt.Tooltip("e", title="Étape"), alt.Tooltip("plan", title="Plan"), alt.Tooltip("t", title="Vitesse"), alt.Tooltip("tc", title="Consommation")]))
        st.caption(f"La propulsion croît comme {_puissance(P)} de la vitesse. Mieux vaut des vitesses proches les unes des autres qu'une étape très rapide.")
    with b:
        st.subheader("Ce que compte l'objectif")
        L = [("Carburant", "carburant_eur"), ("Quotas CO₂", "ets_eur"), ("Inconfort", "inconfort_eur"), ("Retard hors tolérance", "retard_eur"), ("Coût total minimisé", "objectif")]
        tableau(pd.DataFrame({"En euros": [n for n, _ in L], "Horaire publié": [fr(ref[k]) for _, k in L], "Plan optimisé": [fr(opt[k]) for _, k in L],
                              "Écart": [fr(opt[k] - ref[k], 0, True) for _, k in L]}))
        st.caption(f"Carburant et quotas sont de vraies dépenses. Inconfort et retard sont des pénalités fictives qui guident le choix. "
                   f"Gain sur le coût total : {fr(gain(ref, opt, 'objectif'), 1)} %.")


# ================================================================================================================ À VOUS DE NAVIGUER
def defi(ctx):
    ref, opt = ctx.exiger()
    P = ctx.problem()
    titre("À vous de naviguer", "Réglez la vitesse de chaque étape et essayez de faire mieux que l'optimiseur, sans rater une escale.")
    sig = str(abs(hash((source().signature, ctx.scn, ctx.pj, ctx.hs_fact, ctx.tol))))
    cle = lambda i, var: f"defi_{sig}_{i}_{var}"

    def charger(b):
        st.session_state[f"defi_{sig}_route"] = b["choix"][4]
        for i in range(1, P.n + 1):
            r = P.row(i, b["choix"][i - 1])
            st.session_state[cle(i, r.variant)] = _v(r, r.distance_nm / b["t"][i - 1])

    def _bornes(r):
        tmin, tmax = P.bounds(r)
        return float(np.ceil(r.distance_nm / tmax * 100 - 1e-6) / 100), float(np.floor(r.distance_nm / tmin * 100 + 1e-6) / 100)

    def _v(r, v):
        lo, hi = _bornes(r)
        return float(min(max(round(v, 2), lo), hi))

    if f"defi_{sig}_route" not in st.session_state:
        charger(ref)
    g, dr = st.columns([3, 2], gap="large")
    with g:
        x, y = st.columns(2)
        x.button("Partir de l'horaire publié", on_click=charger, args=(ref,), width="stretch")
        y.button("Voir la solution", on_click=charger, args=(opt,), width="stretch")
        noms = {"direct": "Directe", "alt": "Côtière (plus longue, moins de vagues)"}
        route = st.radio("Route Barcelone → Marseille", ["direct", "alt"], format_func=noms.get, key=f"defi_{sig}_route", horizontal=True)
        choix = ["direct"] * 4 + [route, "direct"]
        t = []
        for i in range(1, P.n + 1):
            r = P.row(i, choix[i - 1]); lo, hi = _bornes(r)
            if cle(i, r.variant) not in st.session_state:
                st.session_state[cle(i, r.variant)] = _v(r, r.distance_nm / ref["t"][i - 1])
            v = st.slider(f"{etape(r)} ({fr(r.distance_nm)} milles, vagues de {fr(r.hs_m, 1)} m)", lo, hi, step=0.01, format="%.2f nœuds", key=cle(i, r.variant)) if hi > lo else hi
            t.append(r.distance_nm / v)
    tot, df = P.evaluate(choix, t)
    moi = bilan(P, choix, t, tot, df)
    with dr:
        trop_tot = [j for j in range(1, P.n + 1) if moi["arrivees"][j] < P.earliest[j] - 0.01]
        trop_tard = [j for j in range(1, P.n + 1) if moi["arrivees"][j] > P.latest[j] + P.p["max_late_h"] + 0.01]
        ec = moi["objectif"] - opt["objectif"]
        if trop_tot or trop_tard:
            st.error("Plan refusé", icon=":material/block:")
            for j in trop_tot:
                st.markdown(f"- {VILLES[P.itin.locode[j]]} : arrivée {duree(P.earliest[j] - moi['arrivees'][j])} trop tôt. Ralentissez avant cette escale.")
            for j in trop_tard:
                st.markdown(f"- {VILLES[P.itin.locode[j]]} : retard au-delà du plafond de {fr(P.p['max_late_h'])} h. Accélérez avant cette escale.")
        elif ec < 50:
            st.success("Vous avez trouvé l'optimum.", icon=":material/check_circle:")
        else:
            st.info(f"Plan valable. Il reste **{fr(ec)} €** à gagner.", icon=":material/sailing:")
        tableau(pd.DataFrame({"": ["Carburant (t)", "Carburant et quotas (€)", "Inconfort (€)", "Retard (€)", "Coût total (€)"],
                              **{n: [fr(b["fuel"], 1), fr(b["argent"]), fr(b["inconfort_eur"]), fr(b["retard_eur"]), fr(b["objectif"])]
                                 for n, b in (("Publié", ref), ("Vous", moi), ("Optimum", opt))}}))
        st.markdown("**Vos arrivées**")
        lig = []
        for j in range(1, P.n + 1):
            e, a = moi["arrivees"][j] - P.planned_arr[j], moi["arrivees"][j]
            s = "trop tôt" if j in trop_tot else "refusé" if j in trop_tard else f"{duree(a - P.latest[j])} de retard" if a > P.latest[j] + .009 else "acceptée"
            lig.append(dict(Escale=VILLES[P.itin.locode[j]], Arrivée=heure(a), Écart="0 min" if abs(e) < .009 else ("+" if e > 0 else "−") + duree(e), Fenêtre=s))
        tableau(pd.DataFrame(lig), 1)


# ================================================================================================================ MÉTÉO
def meteo(ctx):
    titre("Et si la mer change ?", "Trois mers types, puis 100 départs de novembre réellement rejoués, de 2006 à 2025.")
    st.subheader("Trois mers types, avec vos réglages")
    L = []
    for s in ("data_ete", "data_moderee", "data_tempete"):
        r = ctx.resoudre(scn=s)
        nom = METEOS[s].split(" (")[0]
        if r is None:
            L.append({"Mer": nom, "Vagues, étape la plus agitée (m)": "–", "Publié (t)": "–", "Optimisé (t)": "aucun plan possible", "Économie (t)": "–", "Économie (%)": "–", "Coût total (%)": "–"}); continue
        a, b = r
        L.append({"Mer": nom, "Vagues, étape la plus agitée (m)": fr(a["df"].hs_m.max(), 1), "Publié (t)": fr(a["fuel"], 1), "Optimisé (t)": fr(b["fuel"], 1),
                  "Économie (t)": fr(a["fuel"] - b["fuel"], 1), "Économie (%)": fr(gain(a, b, "fuel"), 2), "Coût total (%)": fr(gain(a, b, "objectif"), 2)})
    tableau(pd.DataFrame(L))

    nv, pl, fq = lire("novembre_departs.csv"), lire("novembre_plans.csv"), lire("novembre_frequences.csv")
    base = ctx.base
    perso = st.session_state.get("nov_perso")
    if not base:
        cle = (source().signature, ctx.pj, ctx.hs_fact, ctx.tol)
        if perso and perso[0] == cle:
            nv, pl, fq = perso[1]; base = True
        else:
            st.info("La suite de la page utilise les réglages et les données de base du projet, pas les vôtres.", icon=":material/info:")
            if st.button("Recalculer les 100 départs avec mes réglages (environ 20 s)"):
                from ensemble_novembre import analyse
                try:
                    with st.spinner("100 optimisations, puis un plan commun…"):
                        res = analyse(ctx.params, tol=ctx.tol, hs_factor=ctx.hs_fact, donnees=source())
                    st.session_state.nov_perso = (cle, res); st.rerun()
                except (ValueError, TypeError, AssertionError):
                    st.error("Certains départs n'ont aucun plan réalisable avec ces réglages : le calcul groupé n'est pas possible.", icon=":material/block:")
    st.subheader(f"Sur 100 vrais départs, l'économie médiane est de {fr(nv.gain_fuel_pct.median(), 1)} %")
    d = nv.assign(date=[date_fr(x) for x in nv.depart], tg=[fr(x, 2) + " %" for x in nv.gain_fuel_pct], th=[fr(x, 1) + " m" for x in nv.hs_max_m])
    a, b = st.columns(2, gap="large")
    with a:
        pas = 0.25
        lo, hi = np.floor(d.gain_fuel_pct.min() / pas) * pas, np.ceil(d.gain_fuel_pct.max() / pas) * pas
        n, bords = np.histogram(d.gain_fuel_pct, np.arange(min(0, lo), hi + pas / 2, pas))
        h = pd.DataFrame(dict(x0=bords[:-1], x1=bords[1:], n=n)); h["t"] = [f"{fr(u, 2)} à {fr(v, 2)} %" for u, v in zip(h.x0, h.x1)]
        montrer(alt.Chart(h).mark_rect(color=BLEU, stroke="white", strokeWidth=2).encode(
            x=alt.X("x0:Q", axis=axe("Carburant économisé (%)", tickCount=6)), x2="x1:Q", y=alt.Y("n:Q", axis=axe("Nombre de départs", tickMinStep=1, tickCount=6)), y2=alt.datum(0),
            tooltip=[alt.Tooltip("t", title="Économie"), alt.Tooltip("n", title="Départs")]) + repere(d.gain_fuel_pct.median(), "", "x"), 300)
        st.caption("Ligne pointillée : médiane.")
    with b:
        montrer(alt.Chart(d).mark_point(size=70, filled=True, color=BLEU, opacity=.75, stroke="white", strokeWidth=1.5).encode(
            x=alt.X("hs_max_m:Q", axis=axe("Vagues de l'étape la plus agitée (m)")), y=alt.Y("gain_fuel_pct:Q", axis=axe("Carburant économisé (%)", tickCount=6)),
            tooltip=[alt.Tooltip("date", title="Départ"), alt.Tooltip("tg", title="Économie"), alt.Tooltip("th", title="Vagues")]), 300)
        st.caption("Chaque point est un départ. Le gain tend à diminuer quand la mer est forte. Pour en étudier un, choisissez « Un vrai départ de novembre… » à gauche.")

    st.subheader("Avec la direction réelle des vagues, le gain tient et varie moins")
    st.markdown("Des vagues de face freinent plus que des vagues arrière. Le cas de base l'ignore et compte toutes les vagues comme venant de face, ce qui est prudent. "
                "Voici les mêmes 100 départs avec la direction réelle de la houle (réglages de base).")
    di = lire("novembre_direction.csv")
    L = []
    for k, n in (("base", "Toutes les vagues comme de face (cas de base)"), ("direction", "Direction réelle des vagues")):
        q = di[di.modele == k]
        L.append({"Effet des vagues": n, "Publié, en moyenne (t)": fr(q.ref_fuel_t.mean(), 1), "Optimisé, en moyenne (t)": fr(q.opt_fuel_t.mean(), 1), "Économie médiane (%)": fr(q.gain_fuel_pct.median(), 2),
                  "9 départs sur 10 (%)": f"{fr(q.gain_fuel_pct.quantile(.05), 2)} à {fr(q.gain_fuel_pct.quantile(.95), 2)}", "Pire départ (%)": fr(q.gain_fuel_pct.min(), 2)})
    tableau(pd.DataFrame(L))
    st.caption("Coefficients de Kwon (2008) d'après [Lu et al., 2015](https://strathprints.strath.ac.uk/54102/15/Lu_etal_OE2015_prediction_model_for_voyage_optimization_towards_energy_efficient_shipping.pdf), "
               "pour un vent de force 6 : 1 de face, 0,79 de trois quarts avant, 0,45 de travers, 0,14 de l'arrière. Direction moyenne des vagues : ERA5.")

    st.subheader("Un seul plan suffit, décidé avant de connaître la mer")
    q = pl.set_index("plan").surcout_meteo_connue_eur
    st.markdown(f"Suivre l'horaire publié coûte en moyenne **{fr(q['Horaire publie'])} €** de plus que le meilleur plan possible si la météo était connue d'avance. "
                f"Un plan unique ne coûte que **{fr(q['Plan unique novembre, juge hors echantillon'])} €** de plus.")
    nom = {"Horaire publie": "Horaire publié", "Optimal pour la meteo moderee": "Plan optimal de la mer modérée",
           "Plan unique novembre, juge hors echantillon": "Plan unique, calculé sur la moitié des années et jugé sur l'autre", "Meteo connue a l'avance (borne)": "Météo connue d'avance (borne idéale)"}
    x = pl[pl.plan.isin(nom)]
    tableau(pd.DataFrame({"Plan": x.plan.map(nom), "Coût total moyen (€)": [fr(v) for v in x.cout_moyen_eur], "Surcoût moyen (€)": [fr(v) for v in x.surcout_meteo_connue_eur],
                          "Pire surcoût (€)": [fr(v) for v in x.surcout_max_eur]}))
    f = [fr(100 * v) for v in fq.frequence_novembre]
    st.caption(f"Le rapport suppose 30 % d'été calme, 50 % de mer modérée et 20 % de tempête. En rattachant chaque départ de novembre à la mer type la plus proche, on trouve {f[0]}, {f[1]} et {f[2]} %.")


# ================================================================================================================ SENSIBILITÉS
@st.cache_data(show_spinner=False)
def _pareto(signature, scn, pj, hs, tol):
    import json
    from dashboard.commun import probleme
    P = probleme(scn, json.loads(pj), hs, tol)
    return pareto_front(P.legs.drop(columns=["hs_max_m"]), P.itin, P.ship, {**P.p, "hs_mode": "max"}, n_points=8)


def sensibilites(ctx):
    ref, opt = ctx.exiger()
    titre("Ce qui change le résultat", "On change une hypothèse à la fois, on recalcule l'optimum exact, et on regarde ce que devient le gain sur le coût total.")
    P = ctx.params
    essais = [("Tolérance d'arrivée", "0 h", dict(tol=0.0), "4 h", dict(tol=4.0)),
              ("Exposant de puissance", "3,0", dict(speed_exponent=3.0), "3,5", dict(speed_exponent=3.5)),
              ("Part de l'hôtel dans la consommation", "38 %", dict(hotel_share=.38), "25 %", dict(hotel_share=.25)),
              ("Vitesse perdue par mètre de vagues", "1,5 nœud", dict(delta_hs_kn_per_m=1.5), "0", dict(delta_hs_kn_per_m=0.0)),
              ("Prix du carburant", "+25 %", dict(price_mgo_eur_t=P["price_mgo_eur_t"] * 1.25), "−50 %", dict(price_mgo_eur_t=P["price_mgo_eur_t"] * .5)),
              ("Quota CO₂", "0 €/t", dict(co2_price_eur_t=0.0), "200 €/t", dict(co2_price_eur_t=200.0)),
              ("Direction des vagues", "toutes de face", dict(wave_direction=False), "réelle", dict(wave_direction=True)),
              ("Hauteur de vagues retenue", "maximum", dict(hs_mode="max"), "moyenne", dict(hs_mode="mean"))]
    g0 = gain(ref, opt, "objectif")
    L = []
    with st.spinner("Recalcul de l'optimum pour chaque hypothèse…"):
        for nom, ta, a, tb, b in essais:
            ra, rb = ctx.resoudre(**a), ctx.resoudre(**b)
            if ra and rb:
                ga, gb = gain(*ra, "objectif"), gain(*rb, "objectif")
                L.append(dict(n=nom, lo=min(ga, gb), hi=max(ga, gb), a=f"{ta} : {fr(ga, 2)} %", b=f"{tb} : {fr(gb, 2)} %", e=abs(ga - gb)))
        courbe = [(t, ctx.resoudre(tol=t)) for t in np.arange(0, 4.01, .5)]
    d = pd.DataFrame(L).sort_values("e", ascending=False)
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.subheader("Ce qui fait bouger le gain")
        y = alt.Y("n:N", sort=list(d.n), axis=axe_nom(labelPadding=8))
        x = alt.X("lo:Q", axis=axe("Gain sur le coût total (%)", tickCount=6), scale=alt.Scale(domain=[min(0, d.lo.min()), d.hi.max() * 1.05]))
        montrer(alt.Chart(d).mark_bar(size=16, cornerRadius=4, color=BLEU).encode(y=y, x=x, x2="hi:Q", tooltip=[alt.Tooltip("n", title="Hypothèse"), alt.Tooltip("a", title="Un extrême"), alt.Tooltip("b", title="L'autre")])
                + repere(g0, "", "x"), 300)
        st.caption(f"Ligne pointillée : vos réglages ({fr(g0, 2)} %). Survolez une barre pour voir les valeurs testées.")
    with b:
        c = pd.DataFrame([dict(t=t, g=gain(*r, "objectif"), tg=fr(gain(*r, "objectif"), 2) + " %", tt=f"± {fr(t, 1)} h") for t, r in courbe if r])
        st.subheader(f"De {fr(c.g.min(), 1)} à {fr(c.g.max(), 1)} % selon la souplesse")
        X, Y = alt.X("t:Q", axis=axe("Tolérance d'arrivée (± heures)", values=[0, 1, 2, 3, 4])), alt.Y("g:Q", axis=axe("Gain sur le coût total (%)", tickCount=6), scale=alt.Scale(zero=True))
        montrer(alt.Chart(c).mark_line(strokeWidth=2, color=BLEU).encode(x=X, y=Y) + alt.Chart(c).mark_point(size=80, filled=True, color=BLEU, stroke="white", strokeWidth=2, opacity=1).encode(
            x=X, y=Y, tooltip=[alt.Tooltip("tt", title="Tolérance"), alt.Tooltip("tg", title="Gain")]), 300)
    with st.expander("Voir les valeurs testées"):
        tableau(pd.DataFrame({"Hypothèse": d.n, "Un extrême": d.a, "L'autre": d.b, "Amplitude (points)": [fr(v, 2) for v in d.e]}), 3)

    st.subheader("Combien coûte le confort")
    st.markdown("Chaque point est le plan le moins cher pour un niveau d'inconfort donné. L'inconfort augmente avec la durée passée dans des vagues de plus de 2 m.")
    if opt["inconfort"] < .01:
        st.info("Avec cette mer, les vagues ne dépassent jamais le seuil de confort : il n'y a pas d'arbitrage à faire. Essayez la mer modérée ou la tempête.", icon=":material/info:")
        return
    with st.spinner("Calcul des plans intermédiaires…"):
        pf = _pareto_ctx(ctx)
    if pf is None or len(pf) < 2:
        st.info("Un seul plan possible avec ces réglages : il n'y a pas d'arbitrage à montrer.", icon=":material/info:")
        return
    pf = pf.assign(route=np.where(pf.variantes.str.split("-").str[4] == "a", "Route côtière", "Route directe"), tc=[fr(v) + " €" for v in pf.cost_obj_eur], td=[fr(v, 1) + " m²·h" for v in pf.discomfort], k=pf.cost_obj_eur / 1000)
    X = alt.X("discomfort:Q", axis=axe("Inconfort (m²·h)", tickCount=8, format="d"), scale=alt.Scale(zero=False, padding=20)); Y = alt.Y("k:Q", axis=axe("Coût hors inconfort (milliers d'euros)"), scale=alt.Scale(zero=False, padding=20))
    montrer(alt.Chart(pf).mark_line(strokeWidth=2, color=AXE).encode(x=X, y=Y) + alt.Chart(pf).mark_point(size=110, filled=True, stroke="white", strokeWidth=2, opacity=1).encode(
        x=X, y=Y, color=alt.Color("route:N", scale=alt.Scale(domain=["Route directe", "Route côtière"], range=[BLEU, "#6a4ce2"]), legend=alt.Legend(symbolType="circle")),
        shape=alt.Shape("route:N", scale=alt.Scale(domain=["Route directe", "Route côtière"], range=["circle", "diamond"]), legend=None),
        tooltip=[alt.Tooltip("route", title="Barcelone → Marseille"), alt.Tooltip("td", title="Inconfort"), alt.Tooltip("tc", title="Coût")]), 320)
    u, v = pf.iloc[0], pf.iloc[-1]
    st.caption(f"Passer de {fr(v.discomfort, 1)} à {fr(u.discomfort, 1)} m²·h coûte {fr(u.cost_obj_eur - v.cost_obj_eur)} € de plus ({fr(100 * (u.cost_obj_eur / v.cost_obj_eur - 1), 1)} %).")


def _pareto_ctx(ctx):
    f = f"front_pareto_{ctx.scn.replace('data_', '')}.csv"
    if ctx.base and os.path.exists(os.path.join(ROOT, "outputs", f)):      # cas de base : front déjà calculé (12 points)
        return lire(f)
    try:
        return _pareto(source().signature, ctx.scn, ctx.pj, ctx.hs_fact, ctx.tol)
    except (ValueError, TypeError):
        return None


# ================================================================================================================ MÉTHODE
@st.cache_data(show_spinner=False)
def _milp(signature, scn, pj, hs, tol):
    import json
    import time
    from dashboard.commun import probleme
    P = probleme(scn, json.loads(pj), hs, tol)
    exact = P.solve_enumerate()[2]["objective_eur"]
    b = solve_robust_exact({"x": P}, {"x": 1.0})
    rows = []
    for k in (5, 10, 15, 25, 40, 80):
        t0 = time.time(); r = P.solve_milp(k_times=k)
        if r:
            rows.append(dict(k=k, e=100 * (r[2]["objective_eur"] / exact - 1), statut=r[2]["milp_status"], s=time.time() - t0))
    return exact, (b[2]["_lower_eur"], b[2]["_upper_eur"]) if b else None, pd.DataFrame(rows)


def methode(ctx):
    ctx.exiger()
    titre("La méthode, et pourquoi on peut s'y fier", "Un problème convexe, trois algorithmes différents, un même optimum.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Ce qu'on décide")
        st.markdown("Pour chaque étape $i$ : une route $r_i$ et une durée $t_i$, donc une vitesse.")
        st.latex(r"v_i=\frac{d_i}{t_i}+\delta H_i \qquad F_i=\left(\kappa\,v_i^{\,n}+h\right)t_i")
        st.caption("Vitesse dans l'eau : vitesse sur le fond, plus ce que font perdre les vagues. Carburant : propulsion, plus vie à bord. "
                   "Avec l'option « direction réelle », la perte δH est multipliée par un facteur de 1 (vagues de face) à 0,14 (vagues arrière).")
    with b:
        st.subheader("Ce qu'on minimise")
        st.latex(r"\min\sum_i\Big[\pi F_i+\lambda_{CO_2}e_iE_i+\lambda_D\,t_i\,(H_i-2)_+^2\Big]+\sum_j\lambda_j L_j")
        st.caption("Carburant, quotas CO₂, inconfort au-delà de 2 m de vagues, retards. Sous contraintes de fenêtres d'arrivée, de vitesse maximale et de retard plafonné.")
    st.subheader("Trois algorithmes, un même optimum")
    with st.spinner("Résolution par les trois méthodes…"):
        exact, borne, mi = _milp(source().signature, ctx.scn, ctx.pj, ctx.hs_fact, ctx.tol)
    fin = mi.iloc[-1] if len(mi) else None
    tableau(pd.DataFrame([
        {"Méthode": "SciPy, durées continues", "Principe": "Énumère les routes, puis résout un problème convexe", "Coût total (€)": fr(exact, 2)},
        {"Méthode": "Plans sécants", "Principe": "Encadre l'optimum entre deux bornes", "Coût total (€)": f"{fr(borne[0], 2)} à {fr(borne[1], 2)}" if borne else "–"},
        {"Méthode": "MILP, OR-Tools", "Principe": "Choisit parmi 80 durées par route, optimum prouvé sur la grille", "Coût total (€)": fr(exact * (1 + fin.e / 100), 2) if fin is not None else "–"}]), 2)
    if len(mi):
        st.subheader("Le MILP rejoint l'optimum quand la grille s'affine")
        mi = mi.assign(t=[fr(v, 3) + " %" for v in mi.e])
        X = alt.X("k:Q", axis=axe("Durées candidates par route", values=[5, 10, 15, 25, 40, 80], grid=False)); Y = alt.Y("e:Q", axis=axe("Écart avec l'optimum exact (%)", tickCount=5))
        montrer(alt.Chart(mi).mark_line(strokeWidth=2, color=BLEU).encode(x=X, y=Y) + alt.Chart(mi).mark_point(size=80, filled=True, color=BLEU, stroke="white", strokeWidth=2, opacity=1).encode(
            x=X, y=Y, tooltip=[alt.Tooltip("k", title="Durées"), alt.Tooltip("t", title="Écart"), alt.Tooltip("statut", title="Statut")]), 240)
    c, d = st.columns(2, gap="large")
    with c:
        st.subheader("Ce qui a été vérifié")
        st.markdown("- Chaque plan est contrôlé avant affichage : vitesses, fenêtres, retards.\n- Les 21 hauteurs de vagues des trois mers types sont identiques dans deux copies d'ERA5.\n"
                    "- Les requêtes Cypher et leur équivalent sans base donnent les mêmes contraintes.\n- Des tests automatiques couvrent le moteur, les données et chaque page de ce tableau de bord.")
    with d:
        st.subheader("Ce que le modèle ignore")
        st.markdown("- Les courants et le vent. La direction des vagues est une option, réglable à gauche.\n- Les vitesses supérieures à 18 nœuds, alors que le navire peut atteindre 22,7.\n"
                    "- La consommation à quai et FuelEU.\n- Les horaires viennent d'un revendeur, pas de MSC.")


# ================================================================================================================ GRAPHE
def _schema(n):
    """Schéma du graphe, avec le nombre de nœuds quand la base est connectée."""
    L = [("Plan", "résultat"), ("Route", "croisière"), ("Ship", "navire"), ("Leg", "étape"), ("Port", "port"), ("WeatherScenario", "météo"),
         ("WeatherZone", "zone de mer"), ("RegulatoryZone", "zone ECA"), ("Regulation", "règlement")]
    noeuds = " ".join(f'{a} [label="{a}\\n{b}{f" : {n.get(a, 0)}" if n else ""}"];' for a, b in L)
    return ('digraph G { rankdir=LR; bgcolor="transparent"; nodesep=.35; ranksep=.7; node [shape=box, style="rounded,filled", fillcolor="#E8F0FA", color="#2a78d6", '
            'fontname="Helvetica", fontsize=12, fontcolor="#14263A", margin="0.18,0.09"]; edge [color="#8493A3", fontname="Helvetica", fontsize=9, fontcolor="#5B6B7D", arrowsize=.7]; '
            + noeuds + 'Plan -> Route [label="FOR_ROUTE"]; Plan -> Leg [label="USES"]; Plan -> WeatherScenario [label="UNDER"]; Route -> Ship [label="FOR_SHIP"]; Route -> Leg [label="HAS_LEG"]; '
            'Route -> Port [label="CALLS_AT"]; Leg -> Port [label="DEPARTS_FROM\\nARRIVES_AT"]; Leg -> WeatherZone [label="CROSSES"]; WeatherScenario -> WeatherZone [label="OBSERVED"]; '
            'Leg -> RegulatoryZone [label="CROSSES"]; Ship -> Regulation [label="SUBJECT_TO"]; Regulation -> RegulatoryZone [label="APPLIES_TO"]; }')


COLONNES = dict(compatible="Navire admis", locode="Code", name="Nom", max_loa_m="Longueur admise (m)", max_draft_m="Tirant d'eau admis (m)",
                leg_id="Étape", leg_no="N°", variant="Route", distance_nm="Milles", from_port="De", to_port="Vers", hs_m="Vagues max (m)", hs_mean_m="Vagues moyennes (m)",
                dir_factor="Facteur de direction", waves_from_deg="Vagues venant de (°)", eca_fraction="Part en zone ECA", ets_share="Part soumise aux quotas",
                speed_limit_kn="Vitesse limitée (nœuds)", speed_fraction="Part à vitesse limitée", stop_no="Escale n°", stay_h="Durée d'escale (h)",
                earliest_arrival_h="Arrivée au plus tôt (h)", latest_arrival_h="Arrivée au plus tard (h)", planned_arrival_h="Arrivée publiée (h)",
                planned_departure_h="Départ publié (h)", regulation="Règlement", zone="Zone", max_sulfur_pct="Soufre maximal (%)", type="Type", fraction="Part de l'étape",
                scenario="Météo")
Q_PLANS = """
MATCH (pl:Plan)
RETURN pl.scenario AS `Météo`, pl.label AS Plan, pl.fuel_t AS `Carburant (t)`, pl.objective_eur AS `Coût total (€)`, pl.gain_fuel_pct AS `Économie (%)`
ORDER BY pl.scenario, pl.fuel_t DESC
"""
Q_ECO = """
MATCH (r:Plan {scenario: 'data_moderee', label: 'reference'})-[ur:USES]->(l:Leg)<-[uo:USES]-(o:Plan {scenario: 'data_moderee', label: 'optimise'})
RETURN l.id AS `Étape`, ur.v_sog_kn AS `Vitesse publiée`, uo.v_sog_kn AS `Vitesse optimisée`, round((ur.fuel_t - uo.fuel_t) * 100) / 100 AS `Économie (t)`
ORDER BY `Économie (t)` DESC
"""


def _enregistrer_env(uri, user, pwd):
    """Écrit .env à côté de config.py, lisible par l'utilisateur seul. Ce fichier est exclu de git."""
    from dotenv import set_key
    f = os.path.join(ROOT, ".env")
    if not os.path.exists(f):
        os.close(os.open(f, os.O_CREAT | os.O_WRONLY, 0o600))
    for k, v in dict(NEO4J_URI=uri, NEO4J_USER=user, NEO4J_PASSWORD=pwd, NEO4J_DATABASE=cfg.NEO4J_DATABASE or "").items():
        set_key(f, k, v)


def _charger(drv, wipe=False):
    with st.spinner("Chargement du navire, des ports, des étapes, des règlements et des 103 météos, puis calcul des plans…"):
        charger(drv, wipe)


def _formulaire():
    ss = st.session_state
    if ss.neo_etat == "perdue":
        st.error("Neo4j ne répond pas, ou refuse la connexion. Vérifiez que la base est démarrée, puis l'adresse et le mot de passe.", icon=":material/block:")
        with st.expander("Message technique"):
            st.code(ss.neo_erreur[:500], language=None)
    st.markdown("1. Ouvrez **Neo4j Desktop** et démarrez votre base.\n2. Entrez ci-dessous le mot de passe choisi à sa création.\n"
                "3. Si la base est vide, la croisière y est chargée toute seule.")
    with st.form("neo"):
        a, b, c = st.columns(3)
        uri = a.text_input("Adresse", cfg.NEO4J_URI); user = b.text_input("Utilisateur", cfg.NEO4J_USER)
        pwd = c.text_input("Mot de passe", type="password", help="Laissez vide pour utiliser celui du fichier .env." if cfg.NEO4J_PASSWORD else None)
        garder = st.checkbox("Me connecter automatiquement la prochaine fois", help="Enregistre le mot de passe en clair dans le fichier .env du projet, sur cet ordinateur. Ne partagez pas ce fichier.")
        ok = st.form_submit_button("Se connecter", type="primary")
    if ok:
        mdp = pwd or cfg.NEO4J_PASSWORD or ""
        try:
            with st.spinner("Connexion…"):
                dr = connecter(uri, user, mdp)
                vide = not gr.contenu(dr, cfg.NEO4J_DATABASE)
            if vide:
                _charger(dr)
        except Exception as e:
            ss.neo_etat, ss.neo_erreur = "perdue", f"{type(e).__name__}: {e}"
        else:
            ss.neo_driver, ss.neo_etat = dr, "vide"
            if garder:
                _enregistrer_env(uri, user, mdp)
        st.rerun()


def _a_charger(drv):
    n = gr.contenu(drv, cfg.NEO4J_DATABASE)
    if not n:
        st.info("La base est connectée et vide. Il reste à y charger la croisière.", icon=":material/info:")
    else:
        st.warning("La base est connectée, mais la croisière n'y est pas entière. Elle contient : " + ", ".join(f"{v} {k or 'sans type'}" for k, v in n.items()) + ".", icon=":material/warning:")
        st.markdown("Le chargement ajoute ou complète les données du projet. **Il n'efface rien** ; les valeurs de la croisière redeviennent celles du projet.")
    if st.button("Charger la croisière", type="primary", icon=":material/upload:"):
        _charger(drv); st.rerun()
    if n:
        with st.expander("Repartir d'une base propre"):
            oui = st.checkbox(f"Je confirme l'effacement définitif de tout le contenu de cette base ({fr(sum(n.values()))} nœuds)")
            if st.button("Tout effacer, puis charger la croisière", disabled=not oui):
                _charger(drv, wipe=True); st.rerun()


def _rotation(ctx):
    """La croisière telle qu'elle est dans la source : ports en nœuds, étapes en arcs."""
    d = source()
    l, pt = d.etapes(ctx.scenario), d.ports.set_index("locode")
    dot = ['digraph R { rankdir=LR; bgcolor="transparent"; nodesep=.5; ranksep=.3; node [shape=box, style="rounded,filled", fillcolor="#14263A", color="#14263A", fontcolor=white, fontname="Helvetica", fontsize=14, '
           'margin="0.12,0.08"]; edge [fontname="Helvetica", fontsize=13, fontcolor="#14263A", color="#2a78d6", penwidth=1.6];']
    dot += [f'{c} [label="{VILLES[c]}\\n{fr(pt.max_draft_m[c], 1)} m"];' for c in dict.fromkeys(d.itin.locode)]
    dot += [f'{r.from_port} -> {r.to_port} [label="{fr(r.distance_nm)} milles\\nvagues {fr(r.hs_m, 1)} m"{", style=dashed" if r.variant == "alt" else ""}{", constraint=false" if r.leg_no == 6 else ""}];'
            for r in l.itertuples()]
    return " ".join(dot) + "}"


def _ecrire(drv, quoi, *cle, valeur):
    """Sur votre ordinateur, écrit dans la base. En ligne, garde la valeur pour ce visiteur : elle est écrite dans une transaction, toujours annulée."""
    if cfg.MODE_PUBLIC:
        st.session_state.neo_modifs = {**st.session_state.neo_modifs, (quoi, *cle): float(valeur)}
    else:
        (gr.ecrire_vagues if quoi == "vagues" else gr.ecrire_tirant)(drv, *cle, valeur, cfg.NEO4J_DATABASE)


def _modifier(ctx, drv):
    st.subheader("Changez une valeur dans le graphe, tout se recalcule")
    st.markdown("Votre valeur est écrite dans Neo4j dans une transaction, l'optimiseur relit le graphe, puis la transaction est annulée. Votre essai reste visible sur toutes les pages, pour vous seul." if cfg.MODE_PUBLIC else
                "La valeur est écrite dans Neo4j, puis l'optimiseur relit le graphe. Vous pouvez aussi la modifier dans Neo4j Browser et recharger cette page.")
    d = source()
    a, b = st.columns(2, gap="large")
    l = d.etapes(ctx.scenario).set_index("leg_id")
    with a, st.form("ecrire_vagues"):
        e = st.selectbox("Vagues sur l'étape", list(l.index), format_func=lambda i: etape(l.loc[i]) + (" (côtière)" if l.variant[i] == "alt" else "") + f" : {fr(l.hs_m[i], 1)} m")
        v = st.number_input("Nouvelle hauteur (m)", 0.0, 12.0, 6.0, 0.5)
        if st.form_submit_button("Écrire dans Neo4j"):
            _ecrire(drv, "vagues", ctx.scenario, e, valeur=v); st.rerun()
    pt = d.ports.set_index("locode")
    with b, st.form("ecrire_port"):
        c = st.selectbox("Tirant d'eau admis à", list(dict.fromkeys(d.itin.locode)), index=3, format_func=lambda c: f"{VILLES[c]} : {fr(pt.max_draft_m[c], 1)} m")
        v = st.number_input("Nouvelle limite (m)", 5.0, 20.0, 8.0, 0.5, help="Le navire a besoin de " + fr(d.navire.draft_m.iloc[0], 2) + " m.")
        if st.form_submit_button("Écrire dans Neo4j"):
            _ecrire(drv, "tirant", c, valeur=v); st.rerun()
    ec = d.ecarts(fichiers()) if d.signature != fichiers().signature else []
    if ec:
        noms = dict(legs="Étape", itin="Escale", ports="Port", navire="Navire")
        tl = d.legs.drop_duplicates("leg_id").set_index("leg_id")
        mer = lambda s: METEOS[s].split(" (")[0].lower() if s in METEOS else date_fr(s)
        cle = lambda t, k: (etape(tl.loc[k[1]]) + (" côtière" if tl.variant[k[1]] == "alt" else "") + f", mer {mer(k[0])}") if t == "legs" else VILLES.get(k, str(k))
        nb = lambda x: fr(x, 2) if isinstance(x, (int, float, np.number)) else str(x)
        F, G = fichiers().probleme(ctx.scenario, ctx.params, ctx.tol, ctx.hs_fact), ctx.resoudre()
        o0, o1 = F.solve_enumerate(), G and G[1]
        refus = d.ports_refuses(ctx.params)
        if refus:
            st.error(f"Avec ces valeurs, le navire ne peut plus entrer dans : {', '.join(VILLES[c] for c in refus)}. Les autres pages refusent la croisière.", icon=":material/block:")
        elif o1 is None:
            st.error("Avec ces valeurs, aucun plan n'est possible.", icon=":material/block:")
        elif o0:
            grands((f"{fr(o1['fuel'], 1)} t", f"de carburant, plan optimisé (avant : {fr(o0[2]['fuel_t'], 1)} t)"), (f"{fr(o1['objectif'])} €", f"de coût total (avant : {fr(o0[2]['objective_eur'])} €)"))
        st.markdown(f"**Ce qui change par rapport aux fichiers du projet ({len(ec)})**")
        tableau(pd.DataFrame([{"Donnée": f"{noms[t]} {cle(t, k)}", "Propriété": COLONNES.get(c, c), "Dans le graphe": nb(x), "Dans les fichiers": nb(y)} for t, k, c, x, y in ec[:12]]), 2)
        if st.button("Remettre les valeurs du projet", icon=":material/restart_alt:"):
            if cfg.MODE_PUBLIC:
                st.session_state.neo_modifs = {}
            else:
                _charger(drv)
            st.rerun()


def graphe(ctx):
    ss = st.session_state
    drv = ss.get("neo_driver")
    ok = source().origine == "neo4j"
    if ok:
        n = ss.neo_contenu if cfg.MODE_PUBLIC else gr.contenu(drv, cfg.NEO4J_DATABASE)
        titre("L'optimiseur lit ses données dans ce graphe", "Navire, ports, horaires, étapes, règlements et 103 météos sont dans Neo4j. " + ("Tous les calculs partent des valeurs lues dans cette base." if cfg.MODE_PUBLIC else "Chaque page du tableau de bord interroge la base avant de calculer."))
        a, b = st.columns([4, 1])
        a.success(f"Connecté à Neo4j : {fr(sum(n.values()))} nœuds. {'Vos modifications passent par la base.' if cfg.MODE_PUBLIC else 'Le graphe est relu à chaque action.'}", icon=":material/check_circle:")
        if not cfg.MODE_PUBLIC and b.button("Se déconnecter", width="stretch"):
            drv.close(); ss.neo_driver, ss.neo_etat = None, "absente"; st.rerun()
    elif cfg.MODE_PUBLIC:
        n = {}
        titre("La base Neo4j ne répond pas pour le moment", "Le tableau de bord reste entièrement utilisable : il lit les mêmes valeurs dans les fichiers du projet, en attendant.")
    else:
        n = {}
        titre("Connectez le graphe Neo4j", "Tout le projet est fait pour lire ses données dans Neo4j. Sans base, le tableau de bord passe en mode secours et lit les mêmes valeurs dans des fichiers.")
        if drv and ss.neo_etat == "vide":
            _a_charger(drv)
        else:
            _formulaire()
    st.subheader("La croisière dans le graphe" if ok else "La croisière qui sera dans le graphe")
    st.graphviz_chart(_rotation(ctx), width="stretch")
    st.caption(f"Sous chaque port, le tirant d'eau admis. Sur chaque étape, la distance et les vagues de : {ctx.nom}. En pointillé, la route côtière.")
    if ok:
        _modifier(ctx, drv)

    st.subheader("Interroger le graphe")
    if ok and cfg.MODE_PUBLIC:
        from neo4j.exceptions import DriverError, Neo4jError
        try:                                              # la question voit les valeurs essayées par ce visiteur
            with (gr.essai(drv, ss.neo_modifs, cfg.NEO4J_DATABASE) if ss.neo_modifs else nullcontext(drv)) as t:
                _questions(ctx, t, ok)
        except (DriverError, Neo4jError, RuntimeError):       # base coupée entre-temps
            relire_base()
            st.info("Neo4j n'a pas répondu à temps. Reposez la question dans un instant.", icon=":material/info:")
    else:
        _questions(ctx, drv, ok)
    st.subheader("Le schéma")
    st.graphviz_chart(_schema(n), width="stretch")


def _questions(ctx, drv, ok):
    bk = Backend(donnees("data_moderee"), ctx.params, drv if ok else None, cfg.NEO4J_DATABASE if ok else None)
    lire_ = lambda q, **k: gr._lire(drv, cfg.NEO4J_DATABASE)(q, **k)
    etapes_ = lambda: lire_(CYPHER_LEGS_METEO, route=ctx.params["route_id"], ship=ctx.params["ship_id"], scenario=ctx.scenario).drop(columns="scenario") if ok else source().etapes(ctx.scenario)
    Q = {"Quels ports peuvent accueillir le navire ?": (CYPHER_PORTS, bk.compatible_ports),
         "Quelles contraintes pèsent sur chaque étape ?": (CYPHER_LEGS_METEO, etapes_),
         "Quels sont les horaires publiés ?": (CYPHER_ITIN, lambda: bk.itinerary().drop(columns=["source"], errors="ignore")),
         "Quelles règles s'appliquent entre Gênes et Naples ?": (CYPHER_REGS_FOR_LEG, lambda: bk.regulations_for_leg("L1_direct"))}
    if ok:
        Q["Quels plans sont enregistrés ?"] = (Q_PLANS, lambda: lire_(Q_PLANS))
        Q["Où l'optimiseur économise-t-il le carburant ?"] = (Q_ECO, lambda: lire_(Q_ECO))
    if ok and not cfg.MODE_PUBLIC:
        Q["Écrire ma propre requête"] = (None, None)
    q = st.selectbox("Question", list(Q))
    if Q[q][0] is None:
        txt = st.text_area("Requête Cypher (lecture seule)", "MATCH (m:WeatherScenario)-[o:OBSERVED]->(z:WeatherZone)\nRETURN m.id AS depart, z.name AS zone, o.hs_m AS vagues_m\nORDER BY vagues_m DESC LIMIT 10", height=120)
        try:
            res = gr.requete_libre(drv, txt, cfg.NEO4J_DATABASE)
        except Exception as e:
            st.error("Neo4j a refusé cette requête.", icon=":material/block:"); st.code(str(e)[:500], language=None)
            res = None
    else:
        res = Q[q][1]()
    if res is not None and res.empty:
        st.info("Aucun résultat.", icon=":material/search_off:")
    elif res is not None:
        if "max_loa_m" in res:                        # 999 = aucune limite publiée
            res = res.assign(max_loa_m=["sans limite" if x >= 999 else fr(x, 1) for x in res.max_loa_m], max_draft_m=[fr(x, 1) for x in res.max_draft_m])
        st.dataframe(res.rename(columns=COLONNES), width="stretch", hide_index=True)
        st.caption("Réponse de Neo4j, à l'instant." if ok else "Mode secours : réponse calculée sur les fichiers, avec l'équivalent exact de la requête.")
    if Q[q][0]:
        with st.expander("Voir la requête Cypher"):
            st.code(Q[q][0].strip(), language="cypher")


# ================================================================================================================ DONNÉES
def sources(ctx):
    reg = pd.read_csv(os.path.join(ROOT, "sources_registry.csv"))
    n = reg.statut.value_counts()
    titre("D'où vient chaque chiffre", f"{len(reg)} valeurs tracées : {n.get('SOURCÉ', 0)} sourcées, {n.get('CALCULÉ', 0)} calculées, "
          f"{n.get('HYPOTHÈSE', 0)} hypothèses assumées et {n.get('NON TROUVÉ', 0)} non trouvées.")
    a, b = st.columns([2, 3])
    stt = a.multiselect("Statut", list(n.index), placeholder="Tous")
    q = b.text_input("Rechercher", placeholder="prix, port, vagues…")
    v = reg[reg.statut.isin(stt)] if stt else reg
    if q:
        v = v[v.fillna("").astype(str).apply(lambda s: s.str.contains(q, case=False, regex=False)).any(axis=1)]
    if v.empty:
        st.info("Aucune valeur ne correspond à cette recherche.", icon=":material/search_off:")
    else:
        st.dataframe(v[["parametre", "valeur", "unite", "statut", "fiabilite", "source", "url", "reserves"]], width="stretch", hide_index=True, height=430, column_config=dict(
            parametre="Paramètre", valeur="Valeur", unite="Unité", statut="Statut", fiabilite=st.column_config.Column("Fiabilité", help="A : texte officiel. B : source sectorielle. C : estimation ou agrégateur."),
            source="Source", url=st.column_config.LinkColumn("Lien", display_text="ouvrir"), reserves="Réserves"))
    s = source().navire.iloc[0]
    st.subheader("La Goulette est le port le plus juste pour le navire")
    pt = source().ports.set_index("locode").loc[list(dict.fromkeys(source().itin.locode))]
    tableau(pd.DataFrame({"Escale": [VILLES[c] for c in pt.index], "Longueur admise (m)": ["sans limite" if x >= 999 else fr(x, 1) for x in pt.max_loa_m],
                          "Marge en longueur (m)": ["–" if x >= 999 else fr(x - s.loa_m, 1) for x in pt.max_loa_m], "Tirant d'eau admis (m)": [fr(x, 1) for x in pt.max_draft_m],
                          "Marge de tirant d'eau (m)": [fr(x - s.draft_m, 2) for x in pt.max_draft_m]}))
    st.caption(f"MSC Fantasia : {fr(s.loa_m, 2)} m de long, {fr(s.draft_m, 2)} m de tirant d'eau, {fr(s.passengers)} passagers.")
    w = check_data(donnees("data_moderee" if ctx.scn.startswith("nov:") else ctx.scn), ctx.params)[1]
    if w:
        with st.expander("Contrôle automatique des données : points à confirmer"):
            st.markdown("Certaines lignes de ces fichiers contiennent une valeur approximative, contradictoire entre sources ou supposée. Le détail est dans la colonne Réserves ci-dessus.")
            noms = dict(ship="Navire", ports="Ports", itinerary="Horaires", legs="Étapes", leg_zones="Zones traversées")
            for x in w:
                f_ = x.split(".csv")[0]
                st.markdown(f"- {noms.get(f_, f_)} : {x.split(' : ')[-1].split(' ')[0]} lignes")

"""ensemble_novembre.py : le plan optimise face a 100 meteos de novembre reelles (2006-2025).

Repond a trois questions que les trois scenarios (ete / moderee / tempete) ne permettent pas de trancher :
  1. Quel gain attendre a la bonne saison, et avec quelle dispersion ?            -> outputs/novembre_departs.csv
  2. Quel plan UNIQUE choisir avant de connaitre la mer, et que vaut-il hors echantillon ?  -> outputs/novembre_plans.csv
  3. Les probabilites 30/50/20 sont-elles plausibles ?                            -> outputs/novembre_frequences.csv

Plan fixe et mer forte : le plan donne des durees VISEES. Si la houle empeche de les tenir (vitesse maximale reduite), l'etape
dure le minimum possible et le retard se propage, avec sa penalite : duree realisee = max(duree visee, duree minimale).

Usage : python ensemble_novembre.py      (hors ligne, environ 30 s ; donnees : data_novembre/, voir collect_era5_novembre.py)
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from maritime_core import Backend, Problem, load_data, make_problem, scale_weather, with_tolerance, with_wave_direction

HERE = os.path.dirname(os.path.abspath(__file__))


def load_problems(params=None, tol=None, hs_factor=1.0, donnees=None):
    """{date de depart: Problem} : memes etapes et memes horaires que data_moderee, houle de chaque depart de novembre.
    donnees : graphe.Donnees (par exemple lues dans Neo4j) ; None = fichiers CSV."""
    if donnees is not None:
        return {s: donnees.probleme(s, params, tol, hs_factor) for s in donnees.legs.scenario.unique() if not s.startswith("data_")}
    d = load_data(os.path.join(HERE, "data_moderee"))
    bk = Backend(d, params)
    itin = bk.itinerary() if tol is None else with_tolerance(bk.itinerary(), tol)
    legs = bk.leg_constraints()
    P0 = make_problem(bk, legs=legs.assign(dir_factor=1.0), itin=itin)
    hs = pd.read_csv(os.path.join(HERE, "data_novembre", "hs_novembre.csv"))
    out = {}
    for dep, g in hs.groupby("depart"):
        g = g.set_index("leg_id")
        l = scale_weather(legs.assign(hs_m=legs.leg_id.map(g.hs_m), hs_mean_m=legs.leg_id.map(g.hs_mean_m)), hs_factor)
        l = with_wave_direction(l, g.facteur_direction)
        if l.hs_m.isna().any():
            raise ValueError(f"{dep} : houle manquante")
        out[dep] = Problem(l, P0.itin, P0.ship, P0.p)
    return out


class Simulator:
    """Cout d'un plan (variantes, durees visees) sous chaque meteo, calcule en une seule operation vectorielle."""

    def __init__(self, problems, choice):
        self.P = P = next(iter(problems.values()))
        self.choice, self.n = list(choice), P.n
        rows = [[q.row(i, choice[i - 1]) for i in range(1, P.n + 1)] for q in problems.values()]
        self.hs = np.array([[r.hs_m for r in rs] for rs in rows])
        self.hs_loss = np.array([[r.hs_loss_m for r in rs] for rs in rows])
        self.tmin = np.array([[q.bounds(r)[0] for r in rs] for q, rs in zip(problems.values(), rows)])
        self.tmax = np.array([P.bounds(r)[1] for r in rows[0]])
        self.d = np.array([r.distance_nm for r in rows[0]])
        f, e = (np.array([r[c] for r in rows[0]], float) for c in ("eca_fraction", "ets_share"))
        q = P.p
        self.price = (1 - f) * q["price_hfo_eur_t"] + f * q["price_mgo_eur_t"] \
            + q["co2_price_eur_t"] * e * ((1 - f) * q["co2_factor_hfo"] + f * q["co2_factor_mgo"])
        self.stay = np.array([sum(P.stay[1:j]) for j in range(1, P.n + 1)])
        self.latest, self.earliest = np.array(P.latest[1:]), np.array(P.earliest[1:])
        self.pen = np.r_[np.full(P.n - 1, q["late_penalty_stop_eur_h"]), q["late_penalty_eur_h"]]

    def run(self, t):
        q = self.P.p
        tt = np.maximum(np.asarray(t, float), self.tmin)
        fuel = (self.P.kappa * (self.d / tt + q["delta_hs_kn_per_m"] * self.hs_loss) ** self.P.nexp + self.P.hotel_t_h) * tt
        late = np.maximum(0.0, np.cumsum(tt, axis=1) + self.stay - self.latest)
        disc = tt * np.maximum(0.0, self.hs - q["hs_comfort_threshold_m"]) ** 2
        obj = (fuel * self.price + q["comfort_weight_eur"] * disc).sum(1) + late @ self.pen
        return dict(objective_eur=obj, fuel_t=fuel.sum(1), late_sum_h=late.sum(1), late_max_h=late.max(1),
                    non_tenu=(self.tmin > np.asarray(t) + 1e-6).any(1))

    def best_plan(self, starts):
        """Plan minimisant le cout moyen. Plusieurs departs : la duree realisee max(t, tmin) rend le probleme non convexe."""
        lo, hi = self.tmin.min(0), self.tmax
        cum = np.tril(np.ones((self.n, self.n)))
        cons = [{"type": "ineq", "fun": lambda t: cum @ t + self.stay - self.earliest, "jac": lambda t: cum},
                {"type": "ineq", "fun": lambda t: self.latest + self.P.p["max_late_h"] - cum @ t - self.stay, "jac": lambda t: -cum}]
        best = None
        for s in starts:
            r = minimize(lambda t: self.run(t)["objective_eur"].mean() / 1e3, np.clip(s, lo, hi), method="SLSQP",
                         bounds=list(zip(lo, hi)), constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
            ok = (cum @ r.x + self.stay >= self.earliest - 1e-3).all()
            if ok and (best is None or r.fun < best[0]):
                best = (r.fun, r.x)
        return best[1]


def analyse(params=None, tol=None, hs_factor=1.0, donnees=None):
    """params, tol (tolerance en h), hs_factor : None / None / 1.0 = cas de base du rapport."""
    PR = load_problems(params, tol, hs_factor, donnees)
    P0 = next(iter(PR.values()))
    published = np.array([P0.planned_arr[i] - P0.planned_dep[i - 1] for i in range(1, P0.n + 1)])
    rows, opt_t = [], []
    for dep, P in PR.items():
        _, bt, b, _ = P.baseline()
        c, t, o, df = P.solve_enumerate()
        assert P.check_plan(c, t) == [], dep
        opt_t.append(t)
        rows.append(dict(depart=dep, hs_max_m=P.legs[P.legs.variant == "direct"].hs_m.max(), ref_fuel_t=b["fuel_t"], opt_fuel_t=o["fuel_t"],
                         ref_objective_eur=b["objective_eur"], opt_objective_eur=o["objective_eur"], opt_late_sum_h=o["late_sum_h"],
                         horaire_tenable=bool(np.all(np.array(bt) <= published + 1e-6)), variante_l5=c[4],
                         gain_fuel_pct=100 * (1 - o["fuel_t"] / b["fuel_t"]), gain_obj_pct=100 * (1 - o["objective_eur"] / b["objective_eur"])))
    dep = pd.DataFrame(rows)
    ws = dep.opt_objective_eur.values                                   # meteo connue a l'avance
    year = pd.to_datetime(dep.depart).dt.year.values

    # plan unique, par validation croisee : calcule sur les annees paires, juge sur les impaires, et inversement
    def scenario(s):
        if donnees is not None:
            return donnees.probleme(s, params, tol, hs_factor)
        bk = Backend(load_data(os.path.join(HERE, s)), params)
        itin = bk.itinerary() if tol is None else with_tolerance(bk.itinerary(), tol)
        f = pd.read_csv(os.path.join(HERE, "data_novembre", "direction_scenarios.csv")).query("scenario == @s")
        legs = with_wave_direction(scale_weather(bk.leg_constraints(), hs_factor), f.set_index("leg_id").facteur_direction)
        return make_problem(bk, legs=legs, itin=itin)
    mod = scenario("data_moderee")
    mod_c, mod_t = mod.solve_enumerate()[:2]
    direct = ["direct"] * P0.n
    med = np.median(opt_t, axis=0)
    starts = [med, np.array(mod_t), published] + [np.percentile(opt_t, k, axis=0) for k in (25, 75)]
    # variantes : la cotiere est comparee a la directe sur l'echantillon complet
    choices = [direct, direct[:4] + ["alt"] + direct[5:]]
    fits = []
    for c in choices:
        s = Simulator(PR, c)
        t = s.best_plan(starts)
        fits.append((s.run(t)["objective_eur"].mean(), c, t))
    _, saa_c, saa_t = min(fits, key=lambda z: z[0])
    names = np.array(list(PR))
    oos = {k: np.full(len(names), np.nan) for k in ("objective_eur", "fuel_t", "late_sum_h", "late_max_h", "non_tenu")}
    for parity in (0, 1):
        tr, te = names[year % 2 == parity], year % 2 != parity
        t = Simulator({k: PR[k] for k in tr}, saa_c).best_plan(starts)
        r = Simulator({k: PR[k] for k in names[te]}, saa_c).run(t)
        for k in oos:
            oos[k][te] = r[k]

    def line(nom, r, t=None):
        return dict(plan=nom, cout_moyen_eur=r["objective_eur"].mean(), surcout_meteo_connue_eur=(r["objective_eur"] - ws).mean(),
                    surcout_max_eur=(r["objective_eur"] - ws).max(), carburant_moyen_t=np.mean(r["fuel_t"]),
                    departs_avec_duree_non_tenue=int(np.sum(r["non_tenu"])), retard_max_h=np.max(r["late_max_h"]),
                    durees_h="" if t is None else " / ".join(f"{x:.2f}" for x in t))
    plans = pd.DataFrame([
        line("Horaire publie", Simulator(PR, direct).run(published), published),
        line("Optimal pour la meteo moderee", Simulator(PR, mod_c).run(mod_t), mod_t),
        line("Plan unique novembre (100 departs)", Simulator(PR, saa_c).run(saa_t), saa_t),
        line("Plan unique novembre, juge hors echantillon", oos),
        dict(plan="Meteo connue a l'avance (borne)", cout_moyen_eur=ws.mean(), surcout_meteo_connue_eur=0.0, surcout_max_eur=0.0,
             carburant_moyen_t=dep.opt_fuel_t.mean(), departs_avec_duree_non_tenue=0, retard_max_h=np.nan, durees_h="")])

    # frequences : chaque depart est rattache au scenario dont la reference consomme la quantite la plus proche
    ref = {s: scenario(s).baseline()[2]["fuel_t"] for s in ("data_ete", "data_moderee", "data_tempete")}
    near = np.array(list(ref))[np.abs(dep.ref_fuel_t.values[:, None] - np.array(list(ref.values()))).argmin(1)]
    freq = pd.DataFrame([dict(scenario=s, ref_fuel_t=v, frequence_novembre=float((near == s).mean()),
                              part_departs_plus_durs=float((dep.ref_fuel_t > v).mean())) for s, v in ref.items()])
    return dep, plans, freq


def comparer_direction():
    """Gain de chaque depart avec la perte de base (toute vague freine comme de face) et avec la direction reelle des vagues."""
    out = []
    for nom, on in (("base", False), ("direction", True)):
        for dep, P in load_problems({"wave_direction": on}).items():
            b, o = P.baseline()[2], P.solve_enumerate()[2]
            out.append(dict(depart=dep, modele=nom, ref_fuel_t=b["fuel_t"], opt_fuel_t=o["fuel_t"], gain_fuel_pct=100 * (1 - o["fuel_t"] / b["fuel_t"]),
                            gain_obj_pct=100 * (1 - o["objective_eur"] / b["objective_eur"])))
    return pd.DataFrame(out)


def figure(dep, path=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].hist(dep.gain_fuel_pct, bins=np.arange(0, 4.01, 0.25), color="#4c78a8", edgecolor="white")
    ax[0].axvline(dep.gain_fuel_pct.median(), color="r", ls="--", label=f"médiane {dep.gain_fuel_pct.median():.1f} %")
    ax[0].set_xlabel("gain de carburant (%)"); ax[0].set_ylabel("nombre de départs"); ax[0].legend(loc="upper left")
    ax[0].set_title("Gain sur 100 départs de novembre (2006-2025)")
    ax[1].scatter(dep.hs_max_m, dep.gain_fuel_pct, s=22, color="#4c78a8")
    ax[1].set_xlabel("Hs de l'étape la plus agitée (m)"); ax[1].set_ylabel("gain de carburant (%)")
    ax[1].set_title("Le gain tend à diminuer quand la mer est forte")
    plt.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def main():
    warnings.filterwarnings("ignore")
    dep, plans, freq = analyse()
    os.makedirs("outputs/figures", exist_ok=True)
    dep.to_csv("outputs/novembre_departs.csv", index=False)
    plans.to_csv("outputs/novembre_plans.csv", index=False)
    freq.to_csv("outputs/novembre_frequences.csv", index=False)
    di = comparer_direction()
    di.to_csv("outputs/novembre_direction.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    print(dep.describe().round(2).T, plans.round(2), freq.round(3), sep="\n\n")
    print("Horaire publie tenable partout :", int(dep.horaire_tenable.sum()), "/", len(dep), "| cotiere choisie :", int((dep.variante_l5 == "alt").sum()))
    print(di.groupby("modele")[["ref_fuel_t", "opt_fuel_t", "gain_fuel_pct", "gain_obj_pct"]].describe(percentiles=[.05, .5, .95]).round(2).T)
    figure(dep, "outputs/figures/07_novembre.png")


if __name__ == "__main__":
    main()

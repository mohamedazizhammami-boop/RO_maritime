"""Tableau de bord : optimiser la route et la vitesse d'une croisière.     streamlit run app.py   (ou lancer_dashboard)

Moteur : maritime_core.py. Configuration : config.py. Pages : dashboard/. Les données viennent du graphe Neo4j (graphe.py) ; sans base, le tableau de bord passe en mode secours sur les fichiers.
"""
import os
import sys
import warnings

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
st.set_page_config(page_title="Croisière optimisée", page_icon=os.path.join(ROOT, "dashboard", "icone.png"), layout="wide")

from dashboard import pages
from dashboard.commun import CSS, etat_source, lire_source, reglages

st.html(CSS)
ctx = {}


def page(f, titre, icone, url, defaut=False):
    def rendre():
        f(ctx["c"])
    rendre.__name__ = url
    return st.Page(rendre, title=titre, icon=f":material/{icone}:", url_path=url, default=defaut)


GRAPHE = page(pages.graphe, "Graphe Neo4j", "hub", "graphe")
nav = st.navigation({"": [page(pages.synthese, "Synthèse", "sailing", "synthese", True), GRAPHE, page(pages.plan, "Le plan", "route", "plan"),
                          page(pages.souplesse, "Souplesse", "schedule", "souplesse"), page(pages.meteo, "Météo", "waves", "meteo"),
                          page(pages.carburants, "Carburants", "local_gas_station", "carburants"),
                          page(pages.defi, "À vous de naviguer", "sports_esports", "defi")],
                     "Aller plus loin": [page(pages.sensibilites, "Sensibilités", "tune", "sensibilites"), page(pages.methode, "Méthode", "functions", "methode"),
                                         page(pages.sources, "Données et sources", "database", "donnees")]},
                    position="top")
lire_source()
lien = etat_source()
if lien:
    st.sidebar.page_link(GRAPHE, label=lien, icon=":material/arrow_forward:")
ctx["c"] = reglages(relire=False)
nav.run()

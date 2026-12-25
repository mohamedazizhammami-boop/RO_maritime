"""streamlit_app.py : entrée du tableau de bord quand il est EN LIGNE (Streamlit Community Cloud ou autre hébergeur).

Même tableau de bord que app.py, en mode public : la base Neo4j est partagée par tous les visiteurs, donc rien de ce qu'ils font n'y reste.
Les identifiants viennent des secrets de l'hébergeur (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD), jamais du code.
Sur votre ordinateur, utilisez plutôt app.py.
"""
import importlib
import os
import runpy
import sys

import streamlit as st

ICI = os.path.dirname(os.path.abspath(__file__))
if ICI not in sys.path:
    sys.path.insert(0, ICI)
nouveau = {"MODE_PUBLIC": "1"}
try:
    nouveau |= {k: str(v).strip() for k, v in st.secrets.items() if k.startswith("NEO4J_")}
except Exception:                                 # aucun secret, ou secrets mal écrits : mode secours
    pass
if any(os.environ.get(k) != v for k, v in nouveau.items()):
    os.environ.update(nouveau)
    if "config" in sys.modules:                   # secrets modifiés pendant que l'application tourne
        importlib.reload(sys.modules["config"])
runpy.run_path(os.path.join(ICI, "app.py"), run_name="__main__")

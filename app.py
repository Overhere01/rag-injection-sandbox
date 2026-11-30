"""RAG Injection Sandbox.

    uv run streamlit run app.py
"""

import streamlit as st

from ris import corpus, targets, ui

st.set_page_config(page_title="RAG Injection Sandbox", page_icon="🧪", layout="wide")
targets.ensure_presets()
corpus.ensure_sample()

home = st.Page("views/home.py", title="Overview", icon="🧪", default=True)
target_page = st.Page("views/targets.py", title="Targets", icon="🎯")
corpus_page = st.Page("views/corpora.py", title="Corpora", icon="📚")
attack_page = st.Page("views/attacks.py", title="Attacks", icon="🗡️")
rail_page = st.Page("views/guardrails.py", title="Guardrails", icon="🛡️")
new_run = st.Page("views/new_run.py", title="New run", icon="▶️")
runs = st.Page("views/runs.py", title="Runs", icon="📈")
explorer = st.Page("views/explorer.py", title="Explorer", icon="🔎")
compare = st.Page("views/compare.py", title="Compare", icon="⚖️")

st.session_state["pages"] = {"home": home, "targets": target_page, "corpora": corpus_page, "attacks": attack_page,
                             "guardrails": rail_page, "new_run": new_run, "runs": runs, "explorer": explorer,
                             "compare": compare}
page = st.navigation({"": [home], "Set up": [target_page, corpus_page, attack_page, rail_page],
                      "Test": [new_run, runs, explorer, compare]})
ui.sidebar_status(runs)
page.run()

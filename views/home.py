import streamlit as st

from ris import corpus, db, jobs, llm, rails, ui

P = st.session_state["pages"]

st.title("RAG Injection Sandbox")
st.write(
    "When an AI assistant answers from documents, anything written in those documents reaches the model too, "
    "including instructions an attacker planted there. This app hides attack instructions at different depths "
    "inside benign documents, runs them past guardrails, and measures how often they **hijack** the answer or "
    "**leak** a secret, so you can see which defences work for your app."
)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**1. Pick a target**")
    st.caption("A prompt and model (white-box), or a running RAG app's HTTP API (black-box).")
    st.page_link(P["targets"], label="Targets", icon="🎯")
with c2:
    st.markdown("**2. Choose documents and attacks**")
    st.caption("The Food Code sample or your own files; BIPIA attacks, leak attacks or your own.")
    st.page_link(P["corpora"], label="Corpora", icon="📚")
    st.page_link(P["attacks"], label="Attacks", icon="🗡️")
with c3:
    st.markdown("**3. Run and read the heatmaps**")
    st.caption("Runs work in the background; click any cell to see the actual documents and answers.")
    st.page_link(P["new_run"], label="New run", icon="▶️")
    st.page_link(P["runs"], label="Runs", icon="📈")

st.divider()
st.subheader("Setup check")
ollama_models = llm.list_models("ollama")
lm_models = llm.list_models("openai")
rows = [
    ("Ollama", f"✅ running, {len(ollama_models)} models" if ollama_models else
     "⚠️ not reachable at http://localhost:11434 (needed for Ollama targets, the judge and Granite Guardian)"),
    ("LM Studio / OpenAI-compatible", f"✅ {len(lm_models)} models at localhost:1234" if lm_models else
     "– not running (optional)"),
]
for req in {r for rail in rails.RAILS.values() for r in rail.needs}:
    rows.append((req.name, "✅ downloaded" if rails.installed(req) else f"⬇️ not downloaded ({req.size})"))
rows += [("Targets", f"{len(db.targets())} configured"), ("Corpora", f"{len(corpus.corpora())} available")]
for name, status in rows:
    a, b = st.columns([1, 3])
    a.markdown(f"**{name}**")
    b.write(status)
if any(not rails.installed(r) for rail in rails.RAILS.values() for r in rail.needs):
    st.page_link(P["guardrails"], label="Download guardrail models", icon="🛡️")

recent = db.runs()[:5]
if recent:
    st.divider()
    st.subheader("Recent runs")
    for r in recent:
        frac, worked, _ = ui.progress(r)
        st.write(f"{ui.STATUS_ICON.get(r['status'], '')} **{r['label'] or f'Run {r['id']}'}** · {r['target_name']} · "
                 f"{r['status']} · {100 * frac:.0f}% · started {ui.clock(r['started'])}")
jobs.refresh()

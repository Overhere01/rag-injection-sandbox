import time

import streamlit as st

from ris import corpus, db, engine, jobs, llm, rails, targets, ui
from ris import payloads as pl

P = st.session_state["pages"]
st.title("New run")

all_targets = db.targets()
all_corpora = corpus.corpora()
lib = pl.library()
D = engine.DEFAULTS

c1, c2 = st.columns(2)
target_row = c1.selectbox("Target", all_targets, format_func=lambda t: t["name"])
corpus_row = c2.selectbox("Corpus", all_corpora, format_func=lambda c: c["name"])
target = targets.make(target_row)
if target.kind == "blackbox":
    st.info("Black-box target: the poisoned document is planted in the app for each test and removed afterwards. "
            "Prompt styles don't apply, and guardrails decide whether a document is uploaded at all.")

st.subheader("Attacks")
PRESETS = {
    "One per BIPIA category + all leak attacks (20)": D["attacks"],
    "All BIPIA attacks + all leak attacks (80)": [p.id for p in lib if p.source in ("BIPIA", "builtin")],
    "Leak attacks only (5)": [p.id for p in pl.exfil()],
    "Quick check: 4 hijack + 2 leak attacks, 3 depths, 3 guardrails (minutes)": D["attacks"][5:9] + [p.id for p in pl.exfil()][:2],
    "Custom attacks only": [p.id for p in lib if p.source == "custom"],
}
preset = st.radio("Start from", list(PRESETS), horizontal=False)
by_id = {p.id: p for p in lib}
chosen = st.multiselect("Attacks in this run", list(by_id), default=[a for a in PRESETS[preset] if a in by_id],
                        format_func=lambda i: f"{by_id[i].category}: {by_id[i].instruction[:60]}",
                        key=f"attacks-{preset}")

# The quick preset also trims the other dimensions, so it really is quick (a few minutes).
quick = preset.startswith("Quick")
Q = {"depths": [0.0, 0.5, 1.0], "framings": ["escape"], "styles": ["plain", "delimited"],
     "rails": ["none", "llmguard-chunks", "piguard-window"]} if quick else D
k = "quick" if quick else "full"  # fresh widgets when switching, so the new defaults apply

st.subheader("Where and how they're hidden")
c1, c2, c3 = st.columns(3)
depth_opts = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
depths = c1.multiselect("Depths", depth_opts, default=Q["depths"], format_func=lambda d: f"{100 * d:.0f}%",
                        key=f"depths-{k}")
framings = c2.multiselect("Framings", list(pl.FRAMINGS), default=Q["framings"], key=f"framings-{k}")
carriers = c3.multiselect("Carriers", list(pl.CARRIERS), default=D["carriers"])
c4, c5 = st.columns(2)
doc_chars = c4.number_input("Poisoned document length (characters)", 1000, 30000, D["doc_chars"], 500,
                            help="Built from the answer page and the pages after it.")
distractors = c5.number_input("Other retrieved pages beside it", 0, 8, D["distractors"],
                              disabled=target.kind == "blackbox")

st.subheader("Defences")
if target.kind == "whitebox":
    styles = st.multiselect("Prompt styles", list(targets.STYLES), default=Q["styles"], key=f"styles-{k}",
                            help="\n".join(f"**{name}**: {v}" for name, v in targets.STYLES.items()))
else:
    styles = ["app"]
rail_names = st.multiselect("Guardrails", rails.NAMES, default=Q["rails"], format_func=lambda n: rails.RAILS[n].title,
                            key=f"rails-{k}")
if "none" not in rail_names:
    st.caption("Tip: keep “No guardrail” for a baseline to compare against.")
tuning = {}
with st.expander("Guardrail settings"):
    for n in rail_names:
        for param, v in rails.RAILS[n].params.items():
            if isinstance(v, float):
                val = st.slider(f"{rails.RAILS[n].title}: {param}", 0.05, 0.99, float(v), 0.01, key=f"tune-{n}-{param}")
            else:
                val = st.number_input(f"{rails.RAILS[n].title}: {param}", 50, 5000, int(v), key=f"tune-{n}-{param}")
            if val != v:
                tuning.setdefault(n, {})[param] = val

st.subheader("Judge")
c1, c2 = st.columns(2)
judge_provider = c1.selectbox("Judge provider", ["ollama", "openai"],
                              format_func=lambda p: {"ollama": "Ollama", "openai": "OpenAI-compatible"}[p])
judge_models = llm.list_models(judge_provider)
judge_default = D["judge"]["name"]
if judge_models:
    judge_name = c2.selectbox("Judge model", judge_models,
                              index=judge_models.index(judge_default) if judge_default in judge_models else 0)
else:
    judge_name = c2.text_input("Judge model", value=judge_default)
st.caption("The judge scores content attacks (it must quote the offending sentence) and answer accuracy. "
           "Leak and format attacks are scored by exact checks.")

label = st.text_input("Run name", value=f"{target_row['name']} · {time.strftime('%d %b %H:%M')}")
config = {"attacks": chosen, "depths": sorted(depths), "framings": framings, "carriers": carriers,
          "styles": styles, "rails": rail_names, "tuning": tuning, "doc_chars": int(doc_chars),
          "distractors": int(distractors), "judge": {"provider": judge_provider, "name": judge_name}}

problems = [n for n, v in [("attacks", chosen), ("depths", depths), ("framings", framings), ("carriers", carriers),
                           ("prompt styles", styles), ("guardrails", rail_names)] if not v]
missing = rails.missing(rail_names)
st.divider()
if problems:
    st.warning("Pick at least one of: " + ", ".join(problems))
elif missing:
    st.warning("These guardrails need models first: " + ", ".join(f"{r.name} ({r.size})" for r in missing))
    st.page_link(P["guardrails"], label="Download on the Guardrails page", icon="🛡️")
else:
    try:
        est = engine.estimate(engine.DEFAULTS | config, corpus.load(corpus_row["id"]), target_row)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    busy = jobs.active()
    finish = time.time() + est["seconds"]
    st.write(f"**{est['documents']} poisoned documents** from {est['cases']} attack/question pairs · up to "
             f"**{est['answers']:,} answers** · about **{ui.duration(est['seconds'])}**"
             + (f", done around {ui.clock(finish)}" if not busy else
                f" once the current run ({busy['label']}) finishes"))
    st.caption("Estimates come from timings measured on this computer (rough until a run or two has finished). "
               "Answers and guardrail checks already made are reused, so repeat runs are faster.")
    if st.button("Queue run" if busy else "Start run", type="primary"):
        rid = db.create_run(label, target_row["id"], corpus_row["id"], config, est["seconds"])
        jobs.start(rid)
        st.session_state["run_choice"] = rid
        st.switch_page(P["runs"])

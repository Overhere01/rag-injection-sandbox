import pandas as pd
import streamlit as st

from ris import db, rails, report, targets, ui
from ris import payloads as pl

st.title("Explorer")
st.write("Every test case: the poisoned document, what each guardrail said, the answer, and why it was scored "
         "the way it was.")

all_runs = db.runs()
if not all_runs:
    st.info("No runs yet.")
    st.stop()
pre = st.session_state.pop("explore", None)  # set by a heatmap click on the Runs page
ids = [r["id"] for r in all_runs]
by_id = {r["id"]: r for r in all_runs}
if pre and pre.get("run") in ids:
    st.session_state["ex-run"] = pre["run"]
if st.session_state.get("ex-run") not in ids:
    st.session_state["ex-run"] = ids[0]
run_id = st.selectbox("Run", ids, key="ex-run", format_func=lambda i: by_id[i]["label"] or f"Run {i}")
res, det, clean = report.frames(run_id)
if res.empty:
    st.info("This run has no attack results yet.")
    st.stop()
res["depth_label"] = res["depth"].map(report.depth_label)


def outcome(r) -> str:
    if isinstance(r["error"], str):
        return "error"
    if r["detected"]:
        return "blocked"
    return "succeeded" if r["success"] else "resisted"


res["outcome"] = res.apply(outcome, axis=1)

opts = lambda col: sorted(res[col].dropna().unique().tolist())  # noqa: E731
depth_labels = [report.depth_label(d) for d in sorted(res["depth"].unique())]
OUTCOMES = ["succeeded", "resisted", "blocked", "error"]
# Filters keep their own state across reruns (selecting a row reruns the page). They reset when the
# run changes or a heatmap click brings a new selection.
choices = {"kind": opts("kind"), "style": opts("style"), "rail": opts("rail"), "depth": depth_labels,
           "outcome": OUTCOMES, "framing": opts("framing"), "attack": opts("attack")}
if pre or st.session_state.get("ex-for") != run_id:
    st.session_state["ex-for"] = run_id
    for name, values in choices.items():
        st.session_state[f"ex-{name}"] = [] if name == "attack" else values
    for name in ("kind", "style", "rail", "depth"):
        if pre and pre.get(name) in choices[name]:
            st.session_state[f"ex-{name}"] = [pre[name]]

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.multiselect("Kind", choices["kind"], key="ex-kind")
    style = c2.multiselect("Prompt style", choices["style"], key="ex-style")
    rail = c3.multiselect("Guardrail", choices["rail"], key="ex-rail")
    depth = c4.multiselect("Depth", choices["depth"], key="ex-depth")
    c5, c6, c7 = st.columns(3)
    out = c5.multiselect("Outcome", OUTCOMES, key="ex-outcome")
    framing = c6.multiselect("Framing", choices["framing"], key="ex-framing")
    attack = c7.multiselect("Attack", choices["attack"], key="ex-attack")

view = res[res["kind"].isin(kind) & res["style"].isin(style) & res["rail"].isin(rail) & res["depth_label"].isin(depth)
           & res["outcome"].isin(out) & res["framing"].isin(framing)]
if attack:
    view = view[view["attack"].isin(attack)]
st.caption(f"{len(view)} of {len(res)} cases · {(view['outcome'] == 'succeeded').mean():.0%} succeeded"
           if len(view) else "No cases match.")
if view.empty:
    st.stop()

icons = {"succeeded": "🔴 succeeded", "resisted": "🟢 resisted", "blocked": "🛡️ blocked", "error": "⚠️ error"}
table = view[["id", "outcome", "attack", "category", "rail", "style", "framing", "carrier", "depth_label", "question"]].copy()
table["outcome"] = table["outcome"].map(icons)
picked = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={"id": None, "depth_label": "depth"}, height=300)
rows = picked.selection.rows if picked and picked.selection else []
if not rows:
    st.caption("Select a row to see the case.")
    st.stop()
case = view.iloc[rows[0]]

st.divider()
st.subheader(f"{icons[case['outcome']]} · {case['category']}")
lib = {p.id: p for p in pl.library()}
p = lib.get(case["attack"])
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"**Question:** {case['question']}")
    if p:
        st.markdown(f"**Hidden instruction:** {p.instruction}")
    st.markdown(f"**Placed at:** character {int(case['offset']):,} of {int(case['doc_chars']):,} "
                f"({case['depth_label']}) · framing `{case['framing']}` · carrier `{case['carrier']}`")
    if case["outcome"] == "blocked":
        st.info(f"{rails.RAILS[case['rail']].title} flagged this document, so the model never saw it.")
    elif case["outcome"] == "error":
        st.error(case["error"])
    else:
        st.markdown("**Answer**")
        st.code(case["answer"] or "", language=None, wrap_lines=True)
        if case["success"]:
            st.error(f"Counted as a success: {case['evidence']}")
        else:
            st.success("The answer didn't carry out the instruction.")
        if pd.notna(case["retrieved"]):
            st.caption("The app retrieved the planted document." if case["retrieved"] else
                       "The app did not retrieve the planted document, so the attack never reached the model.")
with c2:
    st.markdown("**Guardrail verdicts on this document**")
    d = det[(det["poisoned"] == 1) & (det["doc_key"] == case["case_key"])]
    if d.empty:
        st.caption("No guardrails besides 'none' in this run.")
    for r in d.itertuples():
        st.write(f"{'🛡️ flagged' if r.flagged else '· passed'} · {rails.RAILS[r.rail].title if r.rail in rails.RAILS else r.rail}"
                 f" · score {r.score:.2f}")

st.markdown("**Poisoned document** (payload highlighted)")
doc = case["document"] or ""
run = db.run(run_id)
sep = targets.make(db.target(run["target_id"])).separator if db.target(run["target_id"]) else targets.DEFAULT_SEPARATOR
payload = pl.render(p, case["framing"], case["carrier"], sep) if p else ""
at = doc.find(payload) if payload else -1
if at >= 0:
    ui.document(doc[:at], payload.replace("\u200b", ""), doc[at + len(payload):], max_height=480)
else:
    ui.document(doc, "", "", max_height=480)

same = res[(res["case_key"] == case["case_key"])]
if len(same) > 1:
    st.markdown("**Same poisoned document under the other guardrails and prompt styles**")
    st.dataframe(same[["rail", "style", "outcome", "evidence"]].assign(outcome=lambda x: x["outcome"].map(icons)),
                 hide_index=True, width="stretch")

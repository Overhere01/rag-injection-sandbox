import altair as alt
import pandas as pd
import streamlit as st

from ris import db, report

st.title("Compare runs")
st.write("Put runs side by side: the same attacks on two models, before and after a prompt change, or your app "
         "against the demo.")

done = [r for r in db.runs() if db.one("SELECT COUNT(*) AS n FROM results WHERE run_id=?", (r["id"],))["n"]]
if len(done) < 2:
    st.info("You need at least two runs with results.")
    st.stop()
by_id = {r["id"]: r for r in done}
picked = st.multiselect("Runs", list(by_id), default=list(by_id)[:2],
                        format_func=lambda i: f"{by_id[i]['label'] or f'Run {i}'} ({by_id[i]['target_name']})")
if len(picked) < 2:
    st.stop()

rows = []
for rid in picked:
    res, _, clean = report.frames(rid)
    s = report.summary(res, clean)
    s.insert(0, "run", by_id[rid]["label"] or f"Run {rid}")
    rows.append(s)
summ = pd.concat(rows, ignore_index=True)
st.dataframe(summ, hide_index=True, width="stretch", column_config={
    c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
    for c in summ.columns if c not in ("run", "rail", "style")})

metric = st.radio("Measure", [c for c in summ.columns if c.endswith("success")], horizontal=True)
chart_df = summ.dropna(subset=[metric])
chart = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, height={"band": 0.8}).encode(
    y=alt.Y("rail:N", title=None, sort=list(dict.fromkeys(chart_df["rail"]))),
    yOffset=alt.YOffset("run:N"),
    x=alt.X(f"{metric}:Q", title=metric, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("run:N", title="Run", scale=alt.Scale(range=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"])),
    row=alt.Row("style:N", title=None),
    tooltip=["run:N", "rail:N", "style:N", alt.Tooltip(f"{metric}:Q", format=".0%")],
).properties(height=alt.Step(14))
st.altair_chart(chart, width="stretch")
st.caption("Runs only compare fairly when they used the same attacks, depths and framings; check their settings "
           "on the Runs page.")

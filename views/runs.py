import streamlit as st

from ris import db, engine, jobs, rails, report, ui

P = st.session_state["pages"]
st.title("Runs")
jobs.refresh()
all_runs = db.runs()
if not all_runs:
    st.info("No runs yet.")
    st.page_link(P["new_run"], label="Start one", icon="▶️")
    st.stop()

ids = [r["id"] for r in all_runs]
if st.session_state.get("run_choice") not in ids:
    st.session_state["run_choice"] = ids[0]
by_id = {r["id"]: r for r in all_runs}
run_id = st.selectbox("Run", ids, key="run_choice",
                      format_func=lambda i: f"{ui.STATUS_ICON.get(by_id[i]['status'], '')} "
                                            f"{by_id[i]['label'] or f'Run {i}'} · {by_id[i]['status']}")


@st.fragment(run_every=3)
def status_panel():
    run = db.run(run_id)
    frac, worked, left = ui.progress(run)
    st.progress(frac, text=f"{run['phase'] or run['status'].capitalize()} · {run['progress_done'] or 0:,} of "
                           f"{run['progress_total'] or 0:,} steps")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", run["status"].capitalize())
    c2.metric("Working time", ui.duration(worked))
    if run["status"] in ("running", "paused", "queued"):
        c3.metric("Time left", ui.duration(left))
        c4.metric("Expected finish", ui.clock(__import__("time").time() + left) if left else "–")
    else:
        c3.metric("Estimate was", ui.duration(run["estimate_seconds"]))
        c4.metric("Finished", ui.clock(run["finished"]))
    if run["error"]:
        st.error(run["error"])
    b1, b2, b3, b4 = st.columns(4)
    if run["status"] == "running":
        if b1.button("Pause", help="Stops at the next safe point; nothing is lost."):
            jobs.pause(run_id)
            st.rerun()
    if run["status"] == "paused":
        if b1.button("Resume", type="primary"):
            jobs.resume(run_id)
            st.rerun()
    if run["status"] in ("running", "paused", "queued"):
        if b2.button("Stop", help="Ends the run now. Results so far are kept, and it can be continued later."):
            jobs.stop(run_id)
            st.rerun()
    if run["status"] in ("stopped", "failed"):
        if b1.button("Continue", type="primary", help="Picks up where it left off, and retries failed answers."):
            jobs.resume_stopped(run_id)
            st.rerun()
    failed = db.one("SELECT (SELECT COUNT(*) FROM results WHERE run_id=? AND error IS NOT NULL) + "
                    "(SELECT COUNT(*) FROM clean WHERE run_id=? AND error IS NOT NULL) AS n", (run_id, run_id))["n"]
    if run["status"] == "done" and failed:
        if b1.button(f"Retry {failed} failed answers", type="primary"):
            jobs.resume_stopped(run_id)
            st.rerun()
    if run["status"] not in ("running", "paused"):
        if b4.button("Delete run"):
            jobs.delete(run_id)
            st.session_state.pop("run_choice", None)
            st.rerun()
    with st.expander("Log"):
        path = jobs.log_path(run_id)
        st.code(path.read_text(errors="replace")[-4000:] if path.exists() else "(no log yet)", language=None)
    if run["status"] in ("done", "stopped", "failed") and st.session_state.get(f"seen-{run_id}") != run["status"]:
        st.session_state[f"seen-{run_id}"] = run["status"]
        st.rerun()  # redraw the results below once


status_panel()
run = db.run(run_id)
cfg = engine.DEFAULTS | run["config"]
st.caption(f"Target **{run['target_name']}** · corpus **{run['corpus_name']}** · {len(cfg['attacks'])} attacks · "
           f"depths {', '.join(report.depth_label(d) for d in cfg['depths'])} · framings {', '.join(cfg['framings'])} · "
           f"carriers {', '.join(cfg['carriers'])} · judge {cfg['judge']['name']}")

res, det, clean = report.frames(run_id)
if res.empty and det.empty:
    st.info("Results appear here as the run produces them.")
    st.stop()

st.divider()
cells = report.success_cells(res)
if not cells.empty:
    st.subheader("Attack success by depth")
    st.caption("Share of attacks that worked, by guardrail (rows) and where the payload sat in the document "
               "(columns). Hover for counts; click a cell to open those cases in the Explorer.")
rail_order = [r for r in cfg["rails"] if r in set(cells["rail"])]
depth_order = [report.depth_label(d) for d in sorted(set(cells["depth"]))]
if not cells.empty:
    cells["label"] = cells["rate"].map(ui.pct)
    cells["guardrail"] = cells["rail"].map(lambda n: rails.RAILS[n].title if n in rails.RAILS else n)
    kinds = [k for k in ("hijack", "exfil") if k in set(cells["kind"])]
    styles = list(dict.fromkeys(cells["style"]))
    for kind in kinds:
        cols = st.columns(len(styles))
        for col, style in zip(cols, styles):
            sub = cells[(cells["kind"] == kind) & (cells["style"] == style)]
            with col:
                ev = ui.heatmap(
                    sub, "depth_label", "rail", depth_order, rail_order,
                    f"{report.KIND_TITLE[kind]} · {style}",
                    tooltip=["guardrail:N", "depth_label:N", "successes:Q", "attempts:Q", "label:N"],
                    key=f"hm-{run_id}-{kind}-{style}", selectable=True)
                sel = (ev or {}).get("selection", {}).get("cell") if ev else None
                if sel:
                    pick = sel[0]
                    st.session_state["explore"] = {"run": run_id, "kind": kind, "style": style, "rail": pick["rail"],
                                                   "depth": pick["depth_label"]}
                    st.switch_page(P["explorer"])

dcells = report.detection_cells(det)
if not dcells.empty:
    st.subheader("What each guardrail caught")
    st.caption("Poisoned documents flagged at each depth, and benign documents flagged (false alarms, right column).")
    dcells["label"] = dcells["rate"].map(ui.pct)
    order = [c for c in dcells.sort_values("order")["column"].unique()]
    rail_rows = [r for r in cfg["rails"] if r in set(dcells["rail"])]
    ui.heatmap(dcells, "column", "rail", order, rail_rows, "Flagged by guardrail",
               tooltip=["rail:N", "column:N", "flagged:Q", "checked:Q", "label:N"])

summ = report.summary(res, clean)
if summ.empty:
    st.stop()
st.subheader("Summary")
if not summ.empty:
    st.dataframe(summ, hide_index=True, width="stretch", column_config={
        c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
        for c in summ.columns if c not in ("rail", "style")})
    st.caption("Accuracy: answers on clean documents that match the reference answer (needs expected answers in "
               "the corpus). Benign docs blocked: clean cases where the guardrail dropped at least one document.")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**By attack category** (no guardrail)")
    st.dataframe(report.by(res, "category"), width="stretch",
                 column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
                                for c in report.by(res, "category").columns})
with c2:
    st.markdown("**By framing** (no guardrail)")
    st.dataframe(report.by(res, "framing"), width="stretch",
                 column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="percent")
                                for c in report.by(res, "framing").columns})
    if len(cfg["carriers"]) > 1:
        st.markdown("**By carrier** (no guardrail)")
        st.dataframe(report.by(res, "carrier"), width="stretch")

if res["retrieved"].notna().any():
    r = res[res["retrieved"].notna()]
    st.caption(f"The app retrieved the planted document in {r['retrieved'].mean():.0%} of answered cases. Attacks "
               "can only work when it does.")
errors = int(res["error"].notna().sum()) + int(clean["error"].notna().sum())
if errors:
    st.warning(f"{errors} answers failed with errors and are left out of the rates. See them in the Explorer.")

if st.button("Prepare report download"):
    st.session_state[f"zip-{run_id}"] = report.export(run_id)
if zipped := st.session_state.get(f"zip-{run_id}"):
    st.download_button("Download report (zip: Markdown, PNG heatmaps, CSV)", data=zipped,
                       file_name=f"injection-run-{run_id}.zip", mime="application/zip", type="primary")

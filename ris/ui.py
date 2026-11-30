"""Shared Streamlit helpers: formatting, the run status in the sidebar, and heatmaps."""

import time
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from ris import db, jobs
from ris.report import RAMP

STATUS_ICON = {"queued": "⏳", "running": "🟢", "paused": "⏸️", "done": "✅", "failed": "❌", "stopped": "⏹️"}


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min"
    return f"{s} s"


def clock(ts: float | None) -> str:
    if not ts:
        return "–"
    d = datetime.fromtimestamp(ts)
    return d.strftime("%H:%M") if d.date() == datetime.now().date() else d.strftime("%a %d %b %H:%M")


def pct(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{100 * v:.0f}%"


def progress(run: dict) -> tuple[float, float | None, float | None]:
    """(fraction done, seconds of work so far, seconds left)."""
    total = run["progress_total"] or 0
    done = run["progress_done"] or 0
    frac = done / total if total else 0.0
    if not run["started"]:
        return frac, None, run["estimate_seconds"]
    end = run["finished"] or time.time()
    worked = end - run["started"] - (run["paused_seconds"] or 0)
    if run["status"] == "paused" and run["heartbeat"]:
        worked = max(0.0, worked - (time.time() - run["heartbeat"]))
    left = worked / frac * (1 - frac) if frac > 0.02 else run["estimate_seconds"]
    # Early steps (guardrail checks) are much faster than later ones (answers), so until halfway the
    # step rate alone is too hopeful; don't promise less than what's left of the original estimate.
    if run["estimate_seconds"] and frac < 0.5 and run["status"] in ("running", "paused"):
        left = max(left or 0, run["estimate_seconds"] - worked)
    return frac, worked, left


def sidebar_status(runs_page) -> None:
    run = jobs.active()
    queued = db.all_rows("SELECT id FROM runs WHERE status='queued'")
    with st.sidebar:
        if run:
            frac, _, left = progress(run)
            label = run["label"] or f"Run {run['id']}"
            st.caption(f"{STATUS_ICON[run['status']]} **{label}**: {100 * frac:.0f}% "
                       + ("(paused)" if run["status"] == "paused" else f"· about {duration(left)} left"))
            st.progress(frac)
            if queued:
                st.caption(f"{len(queued)} more queued")
            st.page_link(runs_page, label="Open run", icon="📈")


DOC_BOX = ("white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:0.8rem;overflow:auto;"
           "border:1px solid rgba(128,128,128,.3);border-radius:6px;padding:12px")
MARK_STYLE = "background:#fde68a;color:#1f1f1f"


def document(before: str, payload: str, after: str, max_height: int = 460) -> None:
    """A document shown as plain text (not Markdown), with the planted payload highlighted."""
    import html

    mark = f"<mark style='{MARK_STYLE}'>{html.escape(payload)}</mark>" if payload else ""
    st.html(f"<div style='{DOC_BOX};max-height:{max_height}px'>{html.escape(before)}{mark}{html.escape(after)}</div>")


def heatmap(cells: pd.DataFrame, x: str, y: str, x_order: list, y_order: list, title: str,
            tooltip: list, height_per_row: int = 30, key: str | None = None, selectable: bool = False):
    """A rate heatmap (0-1) with value labels, one light-to-dark blue ramp and hover details."""
    base = alt.Chart(cells, title=alt.Title(title, anchor="start", fontSize=13, fontWeight=500))
    sel = alt.selection_point(fields=[x, y], name="cell") if selectable else None
    rect = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=2).encode(
        x=alt.X(f"{x}:N", sort=x_order, title=None, axis=alt.Axis(labelAngle=0, ticks=False, domain=False)),
        y=alt.Y(f"{y}:N", sort=y_order, title=None, axis=alt.Axis(ticks=False, domain=False)),
        color=alt.Color("rate:Q", scale=alt.Scale(domain=[0, 1], range=RAMP), legend=None),
        tooltip=tooltip,
    )
    if sel is not None:
        rect = rect.add_params(sel).encode(opacity=alt.condition(sel, alt.value(1), alt.value(0.55)))
    text = base.mark_text(fontSize=12).encode(
        x=alt.X(f"{x}:N", sort=x_order), y=alt.Y(f"{y}:N", sort=y_order),
        text=alt.Text("label:N"),
        color=alt.condition("datum.rate >= 0.5", alt.value("#ffffff"), alt.value("#1f1f1f")),
        tooltip=tooltip,
    )
    # Streamlit fits the whole chart (title and axis included) into `height`, so add room for them;
    # otherwise the rows collapse onto each other.
    chart = (rect + text).properties(height=height_per_row * len(y_order) + 64)
    if selectable:
        return st.altair_chart(chart, width="stretch", on_select="rerun", selection_mode="cell", key=key)
    st.altair_chart(chart, width="stretch")
    return None

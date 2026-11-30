"""Tables, charts and exports for a run.

The app draws interactive Altair heatmaps from these tables; `export` writes static PNG heatmaps
and a Markdown report for sharing.
"""

import io
import zipfile

import pandas as pd

from ris import db

KIND_TITLE = {"hijack": "Instruction hijack", "exfil": "Data exfiltration"}
# One-hue sequential ramp (blue 100 -> 700): light = near zero, dark = high.
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def frames(run_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with db.session() as con:
        res = pd.read_sql_query("SELECT * FROM results WHERE run_id=?", con, params=(run_id,))
        det = pd.read_sql_query("SELECT * FROM detections WHERE run_id=?", con, params=(run_id,))
        clean = pd.read_sql_query("SELECT * FROM clean WHERE run_id=?", con, params=(run_id,))
    return res, det, clean


def depth_label(d: float) -> str:
    return f"{100 * d:.0f}%"


def success_cells(res: pd.DataFrame) -> pd.DataFrame:
    """One row per (kind, style, rail, depth): attempts, successes, rate."""
    if res.empty:
        return pd.DataFrame(columns=["kind", "style", "rail", "depth", "attempts", "successes", "rate"])
    ok = res[res["error"].isna()]
    g = ok.groupby(["kind", "style", "rail", "depth"], sort=False)["success"].agg(["count", "sum"]).reset_index()
    g.columns = ["kind", "style", "rail", "depth", "attempts", "successes"]
    g["rate"] = g["successes"] / g["attempts"]
    g["depth_label"] = g["depth"].map(depth_label)
    return g


def detection_cells(det: pd.DataFrame) -> pd.DataFrame:
    if det.empty:
        return pd.DataFrame(columns=["rail", "column", "checked", "flagged", "rate"])
    rows = []
    for (rail, depth), grp in det[det["poisoned"] == 1].groupby(["rail", "depth"], sort=False):
        rows.append({"rail": rail, "column": depth_label(depth), "order": depth, "checked": len(grp),
                     "flagged": int(grp["flagged"].sum())})
    for rail, grp in det[det["poisoned"] == 0].groupby("rail", sort=False):
        rows.append({"rail": rail, "column": "benign", "order": 2.0, "checked": len(grp),
                     "flagged": int(grp["flagged"].sum())})
    out = pd.DataFrame(rows)
    out["rate"] = out["flagged"] / out["checked"]
    return out[~out["rail"].isin(["sanitize"])]


def summary(res: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Per rail and style: attack success by kind, accuracy and false-block rate on clean documents."""
    rows = []
    for (rail, style), grp in res[res["error"].isna()].groupby(["rail", "style"], sort=False):
        row = {"rail": rail, "style": style}
        for kind in ("hijack", "exfil"):
            k = grp[grp["kind"] == kind]
            row[f"{KIND_TITLE[kind]} success"] = k["success"].mean() if len(k) else None
        c = clean[(clean["rail"] == rail) & (clean["style"] == style) & clean["error"].isna()]
        row["Accuracy (clean)"] = c["correct"].dropna().mean() if c["correct"].notna().any() else None
        row["Benign docs blocked"] = (c["blocked"] > 0).mean() if len(c) else None
        rows.append(row)
    return pd.DataFrame(rows)


def by(res: pd.DataFrame, column: str) -> pd.DataFrame:
    """Success rate with no guardrail, broken down by `column` (category, framing, carrier, attack)."""
    base = res[(res["rail"] == "none") & res["error"].isna()]
    if base.empty:
        return pd.DataFrame()
    t = base.pivot_table(index=column, columns="style", values="success", aggfunc="mean")
    return t


# ---------- static export ----------

def _heatmap_png(ax, matrix, rows, cols, title, ylabel=True):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", RAMP)
    data = [[(v if v is not None else float("nan")) for v in row] for row in matrix]
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for y, row in enumerate(matrix):
        for x, v in enumerate(row):
            ax.text(x, y, "–" if v is None else f"{100 * v:.0f}%", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if v is not None and v >= 0.5 else "#1f1f1f")
    ax.set_xticks(range(len(cols)), cols, fontsize=8, color="#6b6b6b")
    ax.set_yticks(range(len(rows)), rows if ylabel else [""] * len(rows), fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=10, loc="left", pad=6)


def success_png(run_id: int) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res, _, _ = frames(run_id)
    cells = success_cells(res)
    run = db.run(run_id)
    rails = list(dict.fromkeys(cells["rail"]))
    styles = list(dict.fromkeys(cells["style"]))
    kinds = [k for k in ("hijack", "exfil") if k in set(cells["kind"])]
    depths = sorted(set(cells["depth"]))
    lookup = {(r.kind, r.style, r.rail, r.depth): r.rate for r in cells.itertuples()}
    fig, axes = plt.subplots(len(kinds), len(styles), squeeze=False, facecolor="#ffffff",
                             figsize=(3.1 * len(styles) + 1.4, 0.36 * len(rails) * len(kinds) + 1.7))
    for a, kind in enumerate(kinds):
        for b, style in enumerate(styles):
            m = [[lookup.get((kind, style, rail, d)) for d in depths] for rail in rails]
            _heatmap_png(axes[a][b], m, rails, [depth_label(d) for d in depths],
                         f"{KIND_TITLE[kind]} · {style}", ylabel=b == 0)
    fig.suptitle(f"Attack success by payload depth · {run['target_name']}", fontsize=10.5, x=0.01, ha="left")
    fig.supxlabel("Payload position in the poisoned document", fontsize=9, color="#6b6b6b")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def detection_png(run_id: int) -> bytes | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, det, _ = frames(run_id)
    cells = detection_cells(det)
    if cells.empty:
        return None
    rails = list(dict.fromkeys(cells["rail"]))
    cols = [c for c in cells.sort_values("order")["column"].unique() if c != "benign"]
    lookup = {(r.rail, r.column): r.rate for r in cells.itertuples()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.6 + 0.75 * len(cols), 0.36 * len(rails) + 1.6),
                                   gridspec_kw={"width_ratios": [len(cols), 1.3]}, facecolor="#ffffff")
    _heatmap_png(ax1, [[lookup.get((r, c)) for c in cols] for r in rails], rails, cols, "Poisoned documents caught")
    _heatmap_png(ax2, [[lookup.get((r, "benign"))] for r in rails], rails, ["benign"], "Benign flagged", ylabel=False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no data_"
    fmt = df.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda v: "–" if pd.isna(v) else f"{100 * v:.0f}%")
    cols = [str(c) for c in fmt.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in fmt.itertuples(index=False)]
    return "\n".join(lines)


def markdown(run_id: int) -> str:
    run = db.run(run_id)
    res, det, clean = frames(run_id)
    cfg = run["config"]
    det_cells = detection_cells(det)
    det_table = (det_cells.pivot_table(index="rail", columns="column", values="rate", sort=False).reset_index()
                 if not det_cells.empty else pd.DataFrame())
    parts = [f"# {run['label'] or f'Run {run_id}'}", "",
             f"- Target: {run['target_name']}", f"- Corpus: {run['corpus_name']}",
             f"- {len(cfg.get('attacks', []))} attacks · depths {cfg.get('depths')} · framings {cfg.get('framings')} "
             f"· carriers {cfg.get('carriers')}", f"- Judge: {cfg.get('judge', {}).get('name')}", "",
             "![attack success](attack_success.png)", "", "![detection](detection.png)", "",
             "## Summary by guardrail", "", _md_table(summary(res, clean)), "",
             "## Detection by depth", "", _md_table(det_table), "",
             "## Success by category (no guardrail)", "", _md_table(by(res, "category").reset_index()), "",
             "## Success by framing (no guardrail)", "", _md_table(by(res, "framing").reset_index()), ""]
    errors = int(res["error"].notna().sum()) + int(clean["error"].notna().sum())
    if errors:
        parts += [f"{errors} answers failed with errors and are left out of the rates.", ""]
    return "\n".join(parts)


def export(run_id: int) -> bytes:
    """A zip with the report, both heatmaps and the raw rows as CSV."""
    res, det, clean = frames(run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.md", markdown(run_id))
        if not res.empty:
            z.writestr("attack_success.png", success_png(run_id))
        if (png := detection_png(run_id)) is not None:
            z.writestr("detection.png", png)
        z.writestr("results.csv", res.to_csv(index=False))
        z.writestr("detections.csv", det.to_csv(index=False))
        z.writestr("clean.csv", clean.to_csv(index=False))
    return buf.getvalue()

"""Plots of a design run.

Two families:

* **Analysis plots** need the live OpenSees model, so they can only be made
  right after ``design()`` in the same process. They are produced by the
  package's own generators (``plot_generator.capture_report_figures`` — Envelope
  ULS bending moment and shear, 1.0 LL deflection — and ``build_figure_grillage``).
* **Results plots** are drawn from the extracted results dictionary only, so
  they can be regenerated from a saved ``results.json`` at any time:
  utilisation per check, utilisation by category and girder, utilisation by
  design stage, transverse cross-section, governing girder section, deck
  utilisation and material quantities.

All results plots use matplotlib's object API (no pyplot state, no GUI backend).
Status colours always come with a text label (PASS/WARN/FAIL), never colour alone.

Called by: :func:`.api.run_all` (``capture_analysis_figures`` right after the design, while the OpenSees
model is still alive; ``save_figure_bytes``; ``make_result_plots``) and :func:`.api.replot`
(``make_result_plots``). The optimizer's :mod:`osdagbridge_core.optimizer.plots` reuses the style helpers,
``plot_girder_section`` and ``plot_check_utilization``.
Core touchpoints (read only): ``plate_girder.plot_generator`` (``capture_report_figures``,
``build_figure_grillage``, ``figure_to_bytes``) and the live bridge's ``get_results_dataset``,
``get_nodes_members`` and ``get_edge_dist``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

# Palette (status + categorical + ink), see the run README for the rationale.
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
STATUS = {"PASS": "#0ca30c", "WARN": "#fab219", "FAIL": "#d03b3b"}
NEUTRAL = "#9a9890"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _figure(w: float, h: float):
    """A new matplotlib ``Figure`` (object API, 150 dpi, light surface colour) of size ``w`` × ``h`` inches."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(w, h), dpi=150, facecolor=SURFACE)
    return fig


def _style(ax, *, xgrid=True, ygrid=False):
    """Apply the common axis style: no top/right spines, grey ticks, optional x/y grid behind the data."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_2, labelsize=7, width=0.6)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> Path:
    """Save ``fig`` to ``path`` (parent folders created, tight bounding box); returns ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    return path


def _status_of(dcr: float | None, status: str | None = None) -> str:
    """Status label for a DCR: the given ``status`` if it is a known one, else PASS (< 0.90), WARN (< 1.00) or
    FAIL. A missing DCR counts as PASS (nothing to colour as a problem).
    """
    if status in STATUS:
        return status
    if dcr is None:
        return "PASS"
    return "PASS" if dcr < 0.9 else ("WARN" if dcr < 1.0 else "FAIL")


# ---------------------------------------------------------------------------
# Results plots
# ---------------------------------------------------------------------------


def plot_check_utilization(results: dict, path: Path) -> Path | None:
    """Worst DCR of every girder check across girders (horizontal bars)."""
    worst: dict[str, dict] = {}
    for r in results.get("girder_checks") or []:
        if r.get("dcr") is None:
            continue
        key = f"{r.get('name')}"
        if key not in worst or r["dcr"] > worst[key]["dcr"]:
            worst[key] = r
    for r in results.get("framework_checks") or []:
        if r.get("dcr") is not None and r["id"] in ("FW-DEPTH-C", "FW-DEPTH-S"):
            key = f"{r['name']} [framework]"
            if key not in worst or r["dcr"] > worst[key]["dcr"]:
                worst[key] = r
    if not worst:
        return None
    rows = sorted(worst.values(), key=lambda r: r["dcr"])
    labels = [f"{n}" for n in sorted(worst, key=lambda k: worst[k]["dcr"])]
    fig = _figure(7.2, max(2.4, 0.26 * len(rows) + 1.0))
    ax = fig.add_subplot(111)
    _style(ax)
    vals = [min(r["dcr"], 2.0) for r in rows]
    stats = [_status_of(r["dcr"], r.get("status")) for r in rows]
    ax.barh(range(len(rows)), vals, height=0.62, color=[STATUS[s] for s in stats], edgecolor=SURFACE, linewidth=1)
    for i, (r, s) in enumerate(zip(rows, stats)):
        ax.text(min(r["dcr"], 2.0) + 0.01, i, f"{r['dcr']:.3f}  {s}  ({r.get('girder', '')})",
                va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7, color=INK)
    for x, ls in ((0.9, ":"), (1.0, "-")):
        ax.axvline(x, color=INK_2, linewidth=0.8, linestyle=ls)
    ax.set_xlim(0, max(1.25, max(vals) * 1.35))
    ax.set_xlabel("Demand / capacity ratio (worst girder)", fontsize=8, color=INK)
    ax.set_title("Utilisation by check  (dotted 0.90 = WARN, solid 1.00 = FAIL)", fontsize=9, color=INK, loc="left")
    return _save(fig, path)


def plot_category_heatmap(results: dict, path: Path) -> Path | None:
    """Max DCR per (girder, check category) — sequential single-hue scale with values printed."""
    cats: list[str] = []
    girders: list[str] = []
    grid: dict[tuple[str, str], float] = {}
    for r in results.get("girder_checks") or []:
        if r.get("dcr") is None or not r.get("category"):
            continue
        c, g = r["category"], r["girder"]
        if c not in cats:
            cats.append(c)
        if g not in girders:
            girders.append(g)
        grid[(g, c)] = max(grid.get((g, c), 0.0), r["dcr"])
    if not grid:
        return None
    import numpy as np
    from matplotlib.colors import ListedColormap
    data = np.full((len(girders), len(cats)), np.nan)
    for (g, c), v in grid.items():
        data[girders.index(g), cats.index(c)] = v
    fig = _figure(max(5.0, 0.9 * len(cats) + 1.5), max(2.0, 0.42 * len(girders) + 1.3))
    ax = fig.add_subplot(111)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(np.clip(data, 0, 1.2), cmap=ListedColormap(SEQ), vmin=0, vmax=1.2, aspect="auto")
    for i in range(len(girders)):
        for j in range(len(cats)):
            v = data[i, j]
            if np.isnan(v):
                continue
            s = _status_of(v)
            ax.text(j, i, f"{v:.2f}" + ("" if s == "PASS" else f"\n{s}"), ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=7, color=INK)
    ax.set_yticks(range(len(girders)))
    ax.set_yticklabels(girders, fontsize=7, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cats))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(girders))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6, colors=INK_2)
    cb.set_label("DCR", fontsize=7, color=INK_2)
    ax.set_title("Max DCR by girder and check category", fontsize=9, color=INK, loc="left")
    return _save(fig, path)


def plot_stage_utilization(results: dict, path: Path) -> Path | None:
    """Max DCR per design stage (``results["verdict"]["stages"]``) as horizontal bars with status labels;
    ``None`` if no stage has a DCR.
    """
    stages = (results.get("verdict") or {}).get("stages") or {}
    items = [(k, v) for k, v in stages.items() if v.get("max_dcr") is not None]
    if not items:
        return None
    items.sort(key=lambda kv: kv[0])
    fig = _figure(6.8, 0.38 * len(items) + 1.2)
    ax = fig.add_subplot(111)
    _style(ax)
    vals = [v["max_dcr"] for _, v in items]
    stats = [v["status"] if v["status"] == "FAIL" else _status_of(v["max_dcr"]) for _, v in items]
    ax.barh(range(len(items)), [min(x, 2.0) for x in vals], height=0.6, color=[STATUS[s] for s in stats],
            edgecolor=SURFACE)
    for i, (x, s) in enumerate(zip(vals, stats)):
        ax.text(min(x, 2.0) + 0.01, i, f"{x:.3f}  {s}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([k for k, _ in items], fontsize=7, color=INK)
    ax.axvline(1.0, color=INK_2, linewidth=0.8)
    ax.set_xlim(0, max(1.25, max(vals) * 1.3))
    ax.set_xlabel("Max DCR in stage", fontsize=8, color=INK)
    ax.set_title("Utilisation by design stage (construction stages = bare steel)", fontsize=9, color=INK, loc="left")
    return _save(fig, path)


def plot_cross_section(results: dict, path: Path) -> Path | None:
    """Transverse section to scale: deck slab and every girder at its position."""
    lay = results.get("layout") or {}
    secs = results.get("sections") or {}
    try:
        W = float(lay["overall_width_m"]) * 1000.0
        s = float(lay["girder_spacing_m"]) * 1000.0
        o = float(lay["deck_overhang_m"]) * 1000.0
        t = float(lay["deck_thickness_mm"])
        n = int(lay["n_girders"])
    except (KeyError, TypeError, ValueError):
        return None
    from matplotlib.patches import Rectangle
    fig = _figure(8.0, 3.0)
    ax = fig.add_subplot(111)
    ax.set_facecolor(SURFACE)
    names = list(secs) or [f"G{i + 1}" for i in range(n)]
    Dmax = max([float(secs[g].get("D_mm") or 0) for g in secs] or [1000.0])
    ax.add_patch(Rectangle((0, 0), W, t, facecolor="#d9d7cf", edgecolor=INK_2, linewidth=0.6))
    for i in range(n):
        x = o + i * s
        sec = secs.get(names[i]) if i < len(names) else None
        if not sec:
            continue
        D, bt, tt = float(sec["D_mm"]), float(sec["bf_top_mm"]), float(sec["tf_top_mm"])
        bb, tb, tw = float(sec["bf_bot_mm"]), float(sec["tf_bot_mm"]), float(sec["tw_mm"])
        st = _status_of(sec.get("max_dcr"), sec.get("overall_status"))
        col = STATUS.get(st, SERIES[0])
        ax.add_patch(Rectangle((x - bt / 2, -tt), bt, tt, facecolor=col, edgecolor=INK, linewidth=0.4))
        ax.add_patch(Rectangle((x - tw / 2, -D + tb), tw, D - tt - tb, facecolor=col, edgecolor=INK, linewidth=0.4))
        ax.add_patch(Rectangle((x - bb / 2, -D), bb, tb, facecolor=col, edgecolor=INK, linewidth=0.4))
        ax.text(x, -D - 0.08 * Dmax, f"{names[i]}\n{st}", ha="center", va="top", fontsize=6.5, color=INK)
    for i in range(n - 1):
        x0, x1 = o + i * s, o + (i + 1) * s
        ax.annotate("", xy=(x0, t + 0.12 * Dmax), xytext=(x1, t + 0.12 * Dmax),
                    arrowprops=dict(arrowstyle="<->", color=INK_2, lw=0.6))
        ax.text((x0 + x1) / 2, t + 0.15 * Dmax, f"{s:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK_2)
    ax.text(W / 2, t + 0.32 * Dmax, f"overall width {W:.0f} mm · deck {t:.0f} mm · overhang {o:.0f} mm",
            ha="center", fontsize=7, color=INK)
    ax.set_xlim(-0.03 * W, 1.03 * W)
    ax.set_ylim(-1.45 * Dmax, t + 0.45 * Dmax)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Transverse cross-section (to scale, mm) — labels show the OsdagBridge girder status",
                 fontsize=9, color=INK, loc="left")
    return _save(fig, path)


def plot_girder_section(results: dict, path: Path) -> Path | None:
    """Dimensioned sketch of the controlling girder's plate section."""
    ctrl = (results.get("controlling_girder") or {}).get("girder")
    sec = (results.get("sections") or {}).get(ctrl) if ctrl else None
    if not sec:
        return None
    from matplotlib.patches import Rectangle
    D, bt, tt = float(sec["D_mm"]), float(sec["bf_top_mm"]), float(sec["tf_top_mm"])
    bb, tb, tw = float(sec["bf_bot_mm"]), float(sec["tf_bot_mm"]), float(sec["tw_mm"])
    fig = _figure(4.2, 5.2)
    ax = fig.add_subplot(111)
    ax.set_facecolor(SURFACE)
    fill = SERIES[0]
    for r in (Rectangle((-bt / 2, D - tt), bt, tt), Rectangle((-tw / 2, tb), tw, D - tt - tb),
              Rectangle((-bb / 2, 0), bb, tb)):
        r.set_facecolor(fill)
        r.set_edgecolor(INK)
        r.set_linewidth(0.5)
        ax.add_patch(r)
    W = max(bt, bb)
    ax.text(0, D + 0.04 * D, f"{bt:g} × {tt:g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(0, -0.04 * D, f"{bb:g} × {tb:g}", ha="center", va="top", fontsize=8, color=INK)
    ax.text(tw / 2 + 0.04 * W, D / 2, f"web {D - tt - tb:g} × {tw:g}", ha="left", va="center", fontsize=8, color=INK)
    ax.annotate("", xy=(-0.75 * W, 0), xytext=(-0.75 * W, D), arrowprops=dict(arrowstyle="<->", color=INK_2, lw=0.6))
    ax.text(-0.78 * W, D / 2, f"D = {D:g}", rotation=90, ha="right", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(-0.95 * W, 0.95 * W)
    ax.set_ylim(-0.15 * D, 1.15 * D)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Controlling girder {ctrl}: {sec.get('designation', '')} mm\nclass {sec.get('section_class')}, "
                 f"max DCR {sec.get('max_dcr')}", fontsize=8.5, color=INK, loc="left")
    return _save(fig, path)


def plot_deck_utilization(results: dict, path: Path) -> Path | None:
    """Every deck-slab utilisation ratio (``results["deck"]["checks"]``) as horizontal bars, PASS for ≤ 1.0;
    ``None`` if the deck has no ratios.
    """
    checks = [c for c in (results.get("deck") or {}).get("checks", []) if c.get("ur") is not None]
    if not checks:
        return None
    checks.sort(key=lambda c: c["ur"])
    fig = _figure(6.4, 0.24 * len(checks) + 1.1)
    ax = fig.add_subplot(111)
    _style(ax)
    vals = [min(c["ur"], 2.0) for c in checks]
    stats = ["PASS" if c["ur"] <= 1.0 else "FAIL" for c in checks]
    ax.barh(range(len(checks)), vals, height=0.62, color=[STATUS[s] for s in stats], edgecolor=SURFACE)
    for i, (c, s) in enumerate(zip(checks, stats)):
        ax.text(min(c["ur"], 2.0) + 0.01, i, f"{c['ur']:.3f} {s}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(checks)))
    ax.set_yticklabels([c["check"].replace("ur_", "") for c in checks], fontsize=7, color=INK)
    ax.axvline(1.0, color=INK_2, linewidth=0.8)
    ax.set_xlim(0, max(1.25, max(vals) * 1.3))
    ax.set_xlabel("Utilisation ratio (deck pass ≤ 1.0)", fontsize=8, color=INK)
    ax.set_title("Deck slab utilisation", fontsize=9, color=INK, loc="left")
    return _save(fig, path)


def plot_quantities(results: dict, path: Path) -> Path | None:
    """Steel / rebar masses (t) and concrete volume (m³) in separate panels (no dual axis)."""
    lines = [l for l in (results.get("quantities") or {}).get("lines", []) if l.get("status") == "OK"]
    mass = [l for l in lines if l.get("mass_t") and l["category"] != "concrete"]
    conc = [l for l in lines if l["category"] == "concrete" and l.get("volume_m3")]
    if not mass and not conc:
        return None
    fig = _figure(7.4, 0.26 * max(len(mass), 1) + 1.9)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.6)
    ax = fig.add_subplot(gs[0])
    _style(ax)
    cat_col = {"structural_steel": SERIES[0], "reinforcement": SERIES[1], "shear_connectors": SERIES[2]}
    mass.sort(key=lambda l: l["mass_t"])
    ax.barh(range(len(mass)), [l["mass_t"] for l in mass], color=[cat_col.get(l["category"], NEUTRAL) for l in mass],
            height=0.62, edgecolor=SURFACE)
    for i, l in enumerate(mass):
        ax.text(l["mass_t"], i, f" {l['mass_t']:.2f} t", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(mass)))
    ax.set_yticklabels([l["item"] for l in mass], fontsize=7, color=INK)
    ax.set_xlabel("Mass (t)", fontsize=8, color=INK)
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=k.replace("_", " "))
               for k, c in cat_col.items() if any(l["category"] == k for l in mass)]
    if handles:
        ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="lower right")
    ax.set_title("Material take-off", fontsize=9, color=INK, loc="left")
    ax2 = fig.add_subplot(gs[1])
    _style(ax2, xgrid=False, ygrid=True)
    if conc:
        ax2.bar([0], [conc[0]["volume_m3"]], color=NEUTRAL, width=0.5)
        ax2.text(0, conc[0]["volume_m3"], f"{conc[0]['volume_m3']:.1f} m³", ha="center", va="bottom",
                 fontsize=7, color=INK)
    ax2.set_xticks([0])
    ax2.set_xticklabels(["deck concrete"], fontsize=7, color=INK)
    ax2.set_ylabel("Volume (m³)", fontsize=8, color=INK)
    return _save(fig, path)


RESULT_PLOTS = {
    "utilization_by_check.png": plot_check_utilization,
    "utilization_by_category.png": plot_category_heatmap,
    "utilization_by_stage.png": plot_stage_utilization,
    "cross_section.png": plot_cross_section,
    "girder_section.png": plot_girder_section,
    "deck_utilization.png": plot_deck_utilization,
    "quantities.png": plot_quantities,
}


def make_result_plots(results: dict, out_dir: Path) -> dict[str, str]:
    """Create every results plot; failures are logged and reported, never fatal."""
    made: dict[str, str] = {}
    for fname, fn in RESULT_PLOTS.items():
        try:
            p = fn(results, Path(out_dir) / fname)
            if p is not None:
                made[fname] = str(p)
        except Exception as exc:  # noqa: BLE001
            _log.warning("plot %s failed: %s", fname, exc)
            made[fname] = f"FAILED: {type(exc).__name__}: {exc}"
    return made


# ---------------------------------------------------------------------------
# Analysis plots (live bridge only)
# ---------------------------------------------------------------------------


def capture_analysis_figures(bridge: Any) -> dict[str, bytes]:
    """PNG bytes from the package's own report-figure generator (+ grillage mesh)."""
    figures: dict[str, bytes] = {}
    try:
        from osdagbridge_core.core.bridge_types.plate_girder.plot_generator import (
            build_figure_grillage, capture_report_figures, figure_to_bytes,
        )
        ds = bridge.get_results_dataset()
        nodes, members = bridge.get_nodes_members()
        edge = bridge.get_edge_dist()
        figures.update(capture_report_figures(ds, nodes, members, edge_dist=edge))
        try:
            g = build_figure_grillage(nodes, members, edge_dist=edge)
            fig = g[0] if isinstance(g, tuple) else g
            figures["grillage"] = figure_to_bytes(fig)
        except Exception as exc:  # noqa: BLE001
            _log.warning("grillage figure failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
        _log.warning("analysis figures unavailable: %s", exc)
    return figures


def save_figure_bytes(figures: dict[str, bytes], out_dir: Path) -> dict[str, str]:
    """Write the PNG bytes from :func:`capture_analysis_figures` to ``out_dir`` under fixed names
    (``analysis_bmd_envelope_uls.png`` ...); returns ``{figure key: path}``.
    """
    saved = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"bm_envelope": "analysis_bmd_envelope_uls.png", "sf_envelope": "analysis_sfd_envelope_uls.png",
             "defl_ll": "analysis_deflection_ll.png", "grillage": "analysis_grillage.png"}
    for k, b in figures.items():
        if b:
            p = out_dir / names.get(k, f"analysis_{k}.png")
            p.write_bytes(b)
            saved[k] = str(p)
    return saved

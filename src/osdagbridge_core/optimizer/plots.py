"""Figures of a PSO run (matplotlib object API, no GUI backend).

* ``pso_convergence``  — best feasible cost of each sub-swarm per iteration, with the
  full analyses marked;
* ``pso_design_space`` — every scored particle: steel mass vs worst check ratio;
* ``pso_variables``    — the winning sub-swarm per variable: particles and swarm best;
* ``pso_analyses``     — cost of every full analysis (PASS/FAIL), and the worst check
  ratio predicted with frozen demands vs the full analysis;
* ``optimum_section`` / ``optimum_utilization`` — the CLI's section sketch and per-check
  utilisation of the optimum.

Called by: user scripts and examples after :meth:`.PSO.run` or :meth:`.PSORun.load` (``pso_plots``). Calls
the CLI plot helpers of :mod:`osdagbridge_core.cli.plate_girder.plots`. No core touchpoints.
"""
from __future__ import annotations

import math
from pathlib import Path

from osdagbridge_core.cli.plate_girder.plots import (
    GRID, INK, INK_2, NEUTRAL, SERIES, SURFACE, _figure, _save, plot_check_utilization, plot_girder_section)

from .pso import PSORun

LABELS = {"total_depth_mm": "Depth D", "top_flange_width_mm": "Top flange width",
          "top_flange_thickness_mm": "Top flange thickness", "bottom_flange_width_mm": "Bottom flange width",
          "bottom_flange_thickness_mm": "Bottom flange thickness", "web_thickness_mm": "Web thickness",
          "stiffeners.intermediate_thickness_mm": "Intermediate stiffener t",
          "stiffeners.bearing_thickness_mm": "Bearing stiffener t",
          "stiffeners.intermediate_spacing_mm": "Stiffener spacing", "n_cross_bracings": "Cross-frames N_cb"}
META = ("candidate", "iteration", "screened", "feasible", "steel_t", "bracing_t", "cost", "max_ratio",
        "violation", "max_check", "demand_set")


def _ax(fig, *args, **kw):
    """A new axes on ``fig`` with the common style (no top/right spines, light y grid)."""
    ax = fig.add_subplot(*args, **kw)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_2, labelsize=9, width=0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return ax


def _thousands(ax, axis: str = "y") -> None:
    """Axis labels with thousands separators, or in lakh ("1.2 L") from 10⁵ upward."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v / 1e5:.1f} L" if abs(v) >= 1e5 else f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _analysis_lines(ax, run: PSORun, label: bool = True) -> None:
    """Dashed line per full analysis; consecutive analyses share one label (A3–A12)."""
    its = run.analysis_iterations
    groups: list[list[int]] = []
    for k, it in enumerate(its):
        ax.axvline(it, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
        if groups and it - its[groups[-1][-1]] == 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    if label:
        for g in groups:
            text = f"A{g[0] + 1}" if len(g) == 1 else f"A{g[0] + 1}–A{g[-1] + 1}"
            ax.text(its[g[0]], 1.0, text, transform=ax.get_xaxis_transform(), fontsize=8, color=INK_2,
                    va="bottom", ha="center" if len(g) == 1 else "left")


def _colors(run: PSORun) -> dict[str, str]:
    """One series colour per candidate, in the order the candidates appear in the history."""
    order = list(dict.fromkeys(r["candidate"] for r in run.history))
    return {c: SERIES[i % len(SERIES)] for i, c in enumerate(order)}


def pso_convergence(run: PSORun, path: Path, currency: str = "INR") -> Path:
    """Best feasible cost of each sub-swarm per iteration, full analyses marked; saved to ``path``."""
    col = _colors(run)
    last = max(r["iteration"] for r in run.history)
    fig = _figure(8.0, 4.4)
    ax = _ax(fig, 111)
    for cand, c in col.items():
        rows = [r for r in run.history if r["candidate"] == cand]
        its = [r["iteration"] for r in rows]
        cost = [r["best"] if r["feasible"] else math.nan for r in rows]
        pruned = its[-1] < last
        ax.step(its, cost, where="post", color=c, linewidth=2,
                label=cand + (f"  (pruned after it {its[-1]})" if pruned else ""))
        if pruned and not math.isnan(cost[-1]):
            ax.plot(its[-1], cost[-1], marker="x", markersize=8, markeredgewidth=2, color=c)
    if run.optimum is not None:
        ax.plot(run.optimum.iteration, run.optimum.cost, marker="*", markersize=14, color=INK,
                markeredgecolor=SURFACE, markeredgewidth=1.2, linestyle="none", zorder=5,
                label="optimum (full analysis)")
    _analysis_lines(ax, run)
    ax.set_xlim(0, last + 1)
    _thousands(ax)
    ax.set_ylabel(f"Best feasible cost ({currency})", fontsize=10, color=INK)
    ax.set_xlabel("PSO iteration   (A1…A4 = full analyses; demands refreshed)", fontsize=10, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("PSO convergence per Stage-I candidate", fontsize=11, color=INK, loc="left", pad=14)
    return _save(fig, path)


def pso_design_space(run: PSORun, path: Path, dcr_limit: float) -> Path:
    """Every checked particle: steel incl. cross-frames (t) vs worst check ratio, coloured by candidate, with
    the search DCR limit and the optimum; saved to ``path``.
    """
    col = _colors(run)
    rows = [r for r in run.particles if not r["screened"]]
    screened = len(run.particles) - len(rows)
    fig = _figure(8.0, 5.0)
    ax = _ax(fig, 111)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    for cand, c in col.items():
        pts = [r for r in rows if r["candidate"] == cand]
        ax.scatter([r["steel_t"] + r["bracing_t"] for r in pts], [min(r["max_ratio"], 2.0) for r in pts], s=14,
                   color=c, alpha=0.55, linewidths=0, label=cand)
    ax.axhline(dcr_limit, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ax.get_xlim()[1], dcr_limit, f"search limit {dcr_limit:g}  ", fontsize=8.5, color=INK_2,
            ha="right", va="bottom")
    if run.optimum is not None:
        ax.plot(run.optimum.steel_t + run.optimum.bracing_t, run.optimum.max_dcr, marker="*", markersize=16, color=INK,
                markeredgecolor=SURFACE, markeredgewidth=1.2, linestyle="none", label="optimum (full analysis)")
    ax.set_ylim(0, 2.05)
    ax.set_xlabel("Structural steel incl. cross-frames (t)", fontsize=10, color=INK)
    ax.set_ylabel("Worst check ratio (clipped at 2)", fontsize=10, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", markerscale=1.5)
    ax.set_title(f"Design space explored: {len(rows)} particles checked, {screened} screened by geometry "
                 f"(not shown)", fontsize=11, color=INK, loc="left")
    return _save(fig, path)


def pso_variables(run: PSORun, path: Path) -> Path | None:
    """One panel per design variable of the winning sub-swarm: particles (grey), swarm best per iteration (blue
    step line), optimum value (dotted). ``None`` if the run has no optimum.
    """
    if run.optimum is None:
        return None
    cand = run.optimum.candidate
    rows = [r for r in run.particles if r["candidate"] == cand and not r["screened"]]
    names = [k for k in rows[0] if k not in META]
    hist = [r for r in run.history if r["candidate"] == cand]
    ncol = 3
    nrow = math.ceil(len(names) / ncol)
    fig = _figure(10.0, 2.6 * nrow + 0.6)
    gs = fig.add_gridspec(nrow, ncol, hspace=0.55, wspace=0.28)
    opt = run.optimum.case.superstructure
    for k, name in enumerate(names):
        ax = _ax(fig, gs[k // ncol, k % ncol])
        ax.scatter([r["iteration"] for r in rows], [r[name] for r in rows], s=7, color=NEUTRAL, alpha=0.35,
                   linewidths=0)
        ax.step([r["iteration"] for r in hist], [r[name] for r in hist], where="post", color=SERIES[0],
                linewidth=2)
        if name == "n_cross_bracings":
            final, unit = opt.n_cross_bracings, ""
        else:
            grp, key = name.split(".") if "." in name else ("girder", name)
            final, unit = getattr(opt.stiffeners if grp == "stiffeners" else opt.girder, key), " mm"
        ax.axhline(final, color=INK, linewidth=0.8, linestyle=":")
        _analysis_lines(ax, run, label=False)
        ax.set_title(f"{LABELS.get(name, name)}  →  {final:g}{unit}", fontsize=9.5, color=INK, loc="left")
        if k // ncol == nrow - 1:
            ax.set_xlabel("iteration", fontsize=9, color=INK)
    fig.suptitle(f"Design variables of the winning sub-swarm ({cand}): particles (grey), "
                 f"swarm best (blue), optimum (dotted)", fontsize=11, color=INK, x=0.06, ha="left")
    return _save(fig, path)


def pso_analyses(run: PSORun, path: Path, dcr_limit: float, currency: str = "INR") -> Path:
    """Left: cost of every full analysis per candidate (filled = PASS, hollow = FAIL). Right: worst check ratio
    predicted with frozen demands vs the full analysis (shows the accuracy of the frozen-demand surrogate).
    Saved to ``path``.
    """
    col = _colors(run)
    fig = _figure(10.0, 4.4)
    gs = fig.add_gridspec(1, 2, width_ratios=(1.25, 1), wspace=0.3)
    left, right = _ax(fig, gs[0]), _ax(fig, gs[1])
    rounds = {it: k + 1 for k, it in enumerate(run.analysis_iterations)}
    # x position of every analysis: its scheduled round; repair analyses (and any analysis outside the
    # schedule) follow the last round as R1, R2, ...
    pos, ticks = {}, [(k, f"A{k}\n{it}") for it, k in rounds.items()]
    for d in run.analysed:
        if getattr(d, "origin", "pso") != "repair" and d.iteration in rounds:
            pos[id(d)] = rounds[d.iteration]
        else:
            pos[id(d)] = len(ticks) + 1
            ticks.append((pos[id(d)], f"R{pos[id(d)] - len(rounds)}"))
    for cand, c in col.items():
        ds = [d for d in run.analysed if d.candidate == cand]
        x = [pos[id(d)] for d in ds]
        left.plot(x, [d.cost for d in ds], color=c, linewidth=1.5, label=cand)
        for xi, d in zip(x, ds):
            left.plot(xi, d.cost, marker="o", markersize=8, color=c if d.passed else SURFACE,
                      markeredgecolor=c, markeredgewidth=1.8, linestyle="none")
        pr = [d for d in ds if d.predicted_dcr is not None]
        right.scatter([d.predicted_dcr for d in pr], [d.max_dcr for d in pr], s=46, color=c,
                      edgecolors=SURFACE, linewidths=1.5, label=cand)
    if run.optimum is not None:
        left.plot(pos.get(id(run.optimum), rounds.get(run.optimum.iteration, len(ticks))), run.optimum.cost, marker="*", markersize=16, color=INK,
                  markeredgecolor=SURFACE, linestyle="none", label="optimum")
    left.set_xticks([k for k, _ in ticks])
    left.set_xticklabels([t for _, t in ticks], fontsize=8 if len(ticks) > 8 else 9)
    left.set_xlabel("analysis (iteration after which it ran; R = repair)", fontsize=9, color=INK)
    _thousands(left)
    left.set_ylabel(f"Cost ({currency})", fontsize=10, color=INK)
    left.legend(fontsize=8.5, frameon=False)
    left.set_title("Every full analysis  (filled = PASS, hollow = FAIL)", fontsize=10.5, color=INK, loc="left")
    vals = [v for d in run.analysed for v in (d.predicted_dcr, d.max_dcr) if v is not None]
    lo, hi = (min(vals) * 0.95, max(vals) * 1.05) if vals else (0.5, 1.2)
    right.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle=":")
    right.axhline(1.0, color=INK_2, linewidth=0.8)
    right.axvline(dcr_limit, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
    right.text(hi, 1.0, "fails above  ", fontsize=8.5, color=INK_2, ha="right", va="bottom")
    right.text(dcr_limit, hi, f" search limit {dcr_limit:g}", fontsize=8.5, color=INK_2, ha="left", va="top")
    right.text(hi, hi, "1:1  ", fontsize=8.5, color=INK_2, ha="right", va="top")
    right.set_xlim(lo, hi)
    right.set_ylim(lo, hi)
    right.grid(axis="x", color=GRID, linewidth=0.6)
    right.set_xlabel("Predicted with frozen demands", fontsize=10, color=INK)
    right.set_ylabel("Full analysis", fontsize=10, color=INK)
    right.set_title("Worst check ratio: frozen demands vs full analysis", fontsize=10.5, color=INK, loc="left")
    return _save(fig, path)


def pso_plots(run: PSORun, out_dir: str | Path, *, dcr_limit: float, currency: str = "INR") -> list[Path]:
    """Write every PSO figure as PNG into ``out_dir``; returns the paths written."""
    out = Path(out_dir)
    if not run.history:                          # no iteration ran (every candidate dropped): nothing to plot
        return []
    paths = [pso_convergence(run, out / "pso_convergence.png", currency),
             pso_design_space(run, out / "pso_design_space.png", dcr_limit),
             pso_variables(run, out / "pso_variables.png"),
             pso_analyses(run, out / "pso_analyses.png", dcr_limit, currency)]
    if run.optimum is not None:
        paths += [plot_girder_section(run.optimum.results, out / "optimum_section.png"),
                  plot_check_utilization(run.optimum.results, out / "optimum_utilization.png")]
    return [p for p in paths if p is not None]

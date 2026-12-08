"""Design reports.

* **PDF / TeX** — produced by the package's own report generator
  (``PlateGirderBridge.generate_design_report`` → ``build_report_payload`` →
  ``generate_report``, LaTeX compiled with ``pdflatex``). The CLI supplies the
  ``ReportRequest`` the GUI's ReportOptionsDialog would build, and the analysis
  figures through the ``cad_generator={"figure_data": ...}`` hook the method
  already supports. CAD (pythonOCC) views are not available headless and are
  omitted, exactly as in the GUI when no CAD model is passed. Without
  ``pdflatex`` the ``.tex`` source is still written.
  The report can be regenerated from a saved run (``state.pkl``) by calling the
  same method on a lightweight stand-in that carries the saved dictionaries.

* **HTML summary** — a self-contained page written by this CLI from the
  extracted results (checks, framework checks, stages, quantities, assumptions,
  embedded plots). It needs no LaTeX and is always produced.

Called by: :func:`.api.run_all` (step 6: ``save_state``, ``pdf_report``, ``html_report``) and
:func:`.api.rereport` (``pdf_report_from_state``, ``html_report``).
Core touchpoints (read only): ``PlateGirderBridge.generate_design_report`` (called as an unbound method so
it also works on the saved stand-in) and ``core.reports.report_generator`` (``ReportMetadata``,
``ReportOptions``, ``ReportRequest``). The GUI's ``ReportOptionsDialog`` is not imported; only the request
it would build is reproduced.
"""
from __future__ import annotations

import base64
import datetime as _dt
import html
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .io_utils import to_jsonable

REPORT_SECTIONS = ["exec_summary", "project_info", "input_parameters", "loads", "analysis", "design_checks",
                   "drawings", "quantities", "standards", "design_log_window", "references"]


def _request(project: dict, out_dir: Path, file_stem: str, sections: list[str] | None):
    """Build the package ``ReportRequest`` (metadata from the ``project:`` section, chosen sections, table of
    contents, PDF on) that the GUI's report dialog would create.
    """
    from osdagbridge_core.core.reports.report_generator import ReportMetadata, ReportOptions, ReportRequest
    project = project or {}
    secs = list(sections or REPORT_SECTIONS)
    metadata = ReportMetadata(
        project_name=project.get("name") or "OsdagBridge design", project_location="",
        designer=project.get("designer") or "", reviewer=project.get("reviewer") or "",
        client=project.get("client") or "", company=project.get("company") or "",
        group_name=project.get("company") or "", subtitle="Rev 0",
        job_number=project.get("job_number") or "", additional_comments=project.get("comments") or "",
        logo_path=project.get("logo_path") or None, report_date=_dt.date.today().isoformat())
    options = ReportOptions(sections=secs, include_figures="drawings" in secs, include_toc=True, include_pdf=True)
    return ReportRequest(metadata=metadata, options=options, output_dir=str(out_dir), file_stem=file_stem)


_REPORT_FIGURE_KEYS = ("bm_envelope", "sf_envelope", "defl_ll")


def pdf_report(bridge: Any, project: dict, out_dir: Path, *, file_stem: str = "design_report",
               sections: list[str] | None = None, figures: dict[str, bytes] | None = None) -> dict:
    """Generate the package's PDF report for a live (or stand-in) bridge object."""
    from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge
    req = _request(project, out_dir, file_stem, sections)
    figure_data = {k: v for k, v in (figures or {}).items() if k in _REPORT_FIGURE_KEYS and v}
    res = PlateGirderBridge.generate_design_report(bridge, req, {"figure_data": dict(figure_data)})
    return {"pdf": getattr(res, "pdf_path", None), "tex": getattr(res, "tex_path", None),
            "note": None if getattr(res, "pdf_path", None) else
            "PDF not produced (pdflatex missing or LaTeX error); see the .tex file and the run log"}


def save_state(bridge: Any, path: Path, figures: dict[str, bytes] | None = None) -> str | None:
    """Pickle what the report generator needs, so reports can be rebuilt without re-running."""
    state = {"input_dict": dict(bridge.input_dict), "output_dict": dict(bridge.output_dict),
             "_lc_summary": getattr(bridge, "_lc_summary", None),
             "_reaction_summary": getattr(bridge, "_reaction_summary", None),
             "applied_braking": getattr(getattr(bridge, "grillage_model", None), "applied_braking", None),
             "figures": {k: v for k, v in (figures or {}).items() if k in _REPORT_FIGURE_KEYS}}
    try:
        with open(path, "wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return None
    except Exception as exc:  # noqa: BLE001 - e.g. an un-picklable object deep in output_dict
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass
        return f"state not saved ({type(exc).__name__}: {exc}); 'report' will need a re-run"


def pdf_report_from_state(state_path: Path, project: dict, out_dir: Path, *, file_stem: str = "design_report",
                          sections: list[str] | None = None) -> dict:
    """Rebuild the PDF/TeX report from a ``state.pkl`` written by :func:`save_state`, without re-running the
    analysis: a ``SimpleNamespace`` with the saved dictionaries stands in for the bridge.
    """
    with open(state_path, "rb") as fh:
        state = pickle.load(fh)
    stand_in = SimpleNamespace(input_dict=state["input_dict"], output_dict=state["output_dict"],
                               _lc_summary=state.get("_lc_summary"), _reaction_summary=state.get("_reaction_summary"),
                               grillage_model=SimpleNamespace(applied_braking=state.get("applied_braking")),
                               # capacity details need the live design objects; the rebuilt report omits them
                               get_dcr_engine_for_selection=lambda girder, case: None)
    return pdf_report(stand_in, project, out_dir, file_stem=file_stem, sections=sections,
                      figures=state.get("figures") or {})


# ---------------------------------------------------------------------------
# HTML summary report
# ---------------------------------------------------------------------------

_CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--bg:#fcfcfb;--card:#ffffff;--pass:#0a7d0a;--warn:#8a5a00;
--fail:#b42828;--flag:#4a3aa7;--accent:#2a78d6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--ink2);margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.tile .k{font-size:12px;color:var(--ink2)}.tile .v{font-size:20px;font-weight:600;margin-top:2px}.tile .v .st{font-size:20px}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.5px}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--ink2);background:#f6f5f2;position:sticky;top:0}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.st{font-weight:700;font-size:11.5px;letter-spacing:.02em}
.PASS{color:var(--pass)}.WARN{color:var(--warn)}.FAIL{color:var(--fail)}
.ASSUMED,.NOT_CONFIGURED,.NOT_AVAILABLE,.INFO,.INCOMPLETE{color:var(--flag)}
.bar{display:inline-block;height:8px;border-radius:0 4px 4px 0;vertical-align:middle;margin-right:6px}
.wrap{overflow-x:auto;max-height:520px;border:1px solid var(--line);border-radius:8px}
figure{margin:12px 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
figure img{max-width:100%;height:auto;display:block}figcaption{font-size:12px;color:var(--ink2);margin-top:6px}
ul{margin:6px 0 0 18px;padding:0}li{margin:3px 0}
.note{background:#fff8e6;border:1px solid #f1d58a;border-radius:8px;padding:10px 14px}
code{font-size:12px}
"""


def _e(x: Any) -> str:
    """HTML-escape ``x`` (``None`` → empty string)."""
    return html.escape("" if x is None else str(x))


def _num(x: Any, nd: int = 3) -> str:
    """Format a number with thousands separators (``nd`` decimals for floats); other values are escaped."""
    if isinstance(x, (int, float)):
        return f"{x:,.{nd}f}" if isinstance(x, float) else f"{x:,}"
    return _e(x)


def _status(s: Any) -> str:
    """A status label as a coloured ``<span>`` (the colour class is the status name)."""
    return f'<span class="st {_e(s)}">{_e(s)}</span>'


def _dcr_cell(d: Any) -> str:
    """A table cell with the DCR and a small bar (green < 0.90, amber < 1.00, red ≥ 1.00)."""
    if not isinstance(d, (int, float)):
        return '<td class="n">—</td>'
    col = "#0ca30c" if d < 0.9 else ("#fab219" if d < 1.0 else "#d03b3b")
    w = int(min(d, 1.5) / 1.5 * 70)
    return f'<td class="n"><span class="bar" style="width:{w}px;background:{col}"></span>{d:.3f}</td>'


def _img(path: str | None, caption: str) -> str:
    """An embedded ``<figure>`` with the PNG at ``path`` as base64 data; empty if the plot failed or is
    missing.
    """
    if not path or str(path).startswith("FAILED") or not Path(path).exists():
        return ""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<figure><img alt="{_e(caption)}" src="data:image/png;base64,{data}"><figcaption>{_e(caption)}</figcaption></figure>'


def html_report(results: dict, plots: dict[str, str], path: Path, *, built_notes: list[str] | None = None) -> Path:
    """Write the self-contained HTML summary page to ``path`` and return it.

    Sections: verdict tiles and failing checks, geometry and sections, design stages, every girder check,
    framework checks, deck slab, material take-off, analysis figures, assumptions/flags/warnings and the
    pipeline stage timings. Plots are embedded, so the page is a single file.
    """
    r = to_jsonable(results)
    v = r.get("verdict", {})
    lay = r.get("layout", {})
    tot = (r.get("quantities") or {}).get("totals") or {}
    proj = (r.get("config") or {}).get("project_name") or "Plate girder bridge"
    run = r.get("run", {})
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width,initial-scale=1'><title>{_e(proj)} — design summary</title>"
             f"<style>{_CSS}</style></head><body><main>",
             f"<h1>{_e(proj)}</h1><p class='sub'>OsdagBridge plate-girder design (CLI run) · "
             f"{_e(run.get('started_at'))} · runtime {_num(run.get('runtime_s'), 1)} s</p>"]
    tiles = [("Extended verdict", _status(v.get("extended_status"))),
             ("OsdagBridge verdict", _status((v.get("package") or {}).get("status"))),
             ("Framework checks", _status((v.get("framework") or {}).get("status"))),
             ("Controlling girder", f"{_e((r.get('controlling_girder') or {}).get('girder'))} · DCR "
                                    f"{_num((r.get('controlling_girder') or {}).get('max_dcr'))}"),
             ("Structural steel", f"{_num(tot.get('structural_steel_t'), 2)} t"),
             ("Deck concrete", f"{_num(tot.get('concrete_m3'), 1)} m³"),
             ("Deck reinforcement", f"{_num(tot.get('reinforcement_t'), 2)} t")]
    parts.append("<div class='tiles'>" + "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{val}</div></div>"
                                                 for k, val in tiles) + "</div>")
    failing = [f"{c.get('girder')} {c.get('name')} (DCR {c.get('dcr')})" for c in r.get("girder_checks") or []
               if c.get("status") == "FAIL"] + list((v.get("framework") or {}).get("failing") or [])
    if failing:
        parts.append("<p class='note'><b>Failing:</b> " + "; ".join(_e(f) for f in failing[:30])
                     + (" …" if len(failing) > 30 else "") + "</p>")

    # layout & sections
    parts.append("<h2>Geometry and sections</h2><table><tr><th>Item</th><th>Value</th></tr>")
    for k, val in lay.items():
        parts.append(f"<tr><td>{_e(k)}</td><td>{_e(val)}</td></tr>")
    parts.append("</table><br><div class='wrap'><table><tr><th>Girder</th><th>Designation (mm)</th><th>D</th><th>t<sub>w</sub></th>"
                 "<th>b<sub>ft</sub>×t<sub>ft</sub></th><th>b<sub>fb</sub>×t<sub>fb</sub></th><th>Class</th>"
                 "<th>b<sub>eff</sub></th><th>max DCR</th><th>Status</th></tr>")
    for g, s in (r.get("sections") or {}).items():
        parts.append(f"<tr><td>{_e(g)}</td><td>{_e(s.get('designation'))}</td><td class='n'>{_num(s.get('D_mm'), 0)}</td>"
                     f"<td class='n'>{_num(s.get('tw_mm'), 0)}</td><td>{_num(s.get('bf_top_mm'), 0)}×{_num(s.get('tf_top_mm'), 0)}</td>"
                     f"<td>{_num(s.get('bf_bot_mm'), 0)}×{_num(s.get('tf_bot_mm'), 0)}</td><td>{_e(s.get('section_class'))}</td>"
                     f"<td class='n'>{_num(s.get('beff_mm'), 0)}</td>{_dcr_cell(s.get('max_dcr'))}"
                     f"<td>{_status(s.get('overall_status'))}</td></tr>")
    parts.append("</table></div>")
    parts.append(_img(plots.get("cross_section.png"), "Transverse cross-section (to scale)"))
    parts.append(_img(plots.get("girder_section.png"), "Controlling girder section"))

    # stages
    parts.append("<h2>Design stages</h2><table><tr><th>Stage</th><th>Checks</th><th>max DCR</th><th>Status</th><th>Failing</th></tr>")
    for st, rec in (v.get("stages") or {}).items():
        parts.append(f"<tr><td>{_e(st)}</td><td class='n'>{rec.get('n_checks')}</td>{_dcr_cell(rec.get('max_dcr'))}"
                     f"<td>{_status(rec.get('status'))}</td><td>{_e('; '.join(rec.get('failing') or []))}</td></tr>")
    parts.append("</table>")
    parts.append(_img(plots.get("utilization_by_stage.png"), "Utilisation by stage"))

    # girder checks
    parts.append("<h2>Girder design checks (OsdagBridge, IRC 22:2015 / IRC 24:2010)</h2>")
    parts.append(_img(plots.get("utilization_by_check.png"), "Worst DCR per check across girders"))
    parts.append(_img(plots.get("utilization_by_category.png"), "Max DCR by girder and category"))
    parts.append("<div class='wrap'><table><tr><th>Girder</th><th>ID</th><th>Check</th><th>Clause</th><th>Stage</th>"
                 "<th>Demand</th><th>Capacity</th><th>Unit</th><th>DCR</th><th>Status</th><th>In GUI verdict</th></tr>")
    for c in r.get("girder_checks") or []:
        parts.append(f"<tr><td>{_e(c.get('girder'))}</td><td>{_e(c.get('check_id'))}</td><td>{_e(c.get('name'))}</td>"
                     f"<td>{_e(c.get('clause'))}</td><td>{_e(c.get('stage'))}</td><td class='n'>{_num(c.get('demand'), 2)}</td>"
                     f"<td class='n'>{_num(c.get('capacity'), 2)}</td><td>{_e(c.get('demand_unit'))}</td>{_dcr_cell(c.get('dcr'))}"
                     f"<td>{_status(c.get('status'))}</td><td>{'yes' if c.get('in_package_verdict') else 'no'}</td></tr>")
    parts.append("</table></div>")
    comp = v.get("completeness") or {}
    if comp.get("missing"):
        parts.append(f"<p class='note'>Required checks not produced by the pipeline: {_e(comp['missing'])} — "
                     f"extended verdict is INCOMPLETE unless something fails.</p>")

    # framework checks
    parts.append("<h2>Framework checks (added by the CLI, not part of the OsdagBridge verdict)</h2>"
                 "<div class='wrap'><table><tr><th>ID</th><th>Girder</th><th>Requirement</th><th>Basis</th>"
                 "<th>Demand</th><th>Capacity</th><th>DCR</th><th>Status</th><th>Note</th></tr>")
    for c in r.get("framework_checks") or []:
        parts.append(f"<tr><td>{_e(c.get('id'))}</td><td>{_e(c.get('girder'))}</td><td>{_e(c.get('name'))}</td>"
                     f"<td>{_e(c.get('basis'))}</td><td class='n'>{_num(c.get('demand'), 1)}</td>"
                     f"<td class='n'>{_num(c.get('capacity'), 1)}</td>{_dcr_cell(c.get('dcr'))}"
                     f"<td>{_status(c.get('status'))}</td><td>{_e(c.get('note'))}</td></tr>")
    parts.append("</table></div>")

    # deck
    parts.append("<h2>Deck slab</h2>")
    parts.append(_img(plots.get("deck_utilization.png"), "Deck utilisation ratios"))
    dres = (r.get("deck") or {}).get("results") or {}
    rebar = [(k, dres.get(k)) for k in sorted(dres) if k.startswith("rebar_") and (k.endswith("_dia") or k.endswith("_spacing")
                                                                                  or k.endswith("_area"))]
    if rebar:
        parts.append("<table><tr><th>Reinforcement</th><th>Value</th></tr>" +
                     "".join(f"<tr><td>{_e(k)}</td><td>{_e(val)}</td></tr>" for k, val in rebar) + "</table>")

    # quantities
    parts.append("<h2>Material take-off</h2>")
    parts.append(_img(plots.get("quantities.png"), "Material quantities"))
    parts.append("<div class='wrap'><table><tr><th>Item</th><th>Category</th><th>Qty</th><th>Volume (m³)</th>"
                 "<th>Mass (t)</th><th>Basis</th><th>Status</th></tr>")
    for l in (r.get("quantities") or {}).get("lines") or []:
        parts.append(f"<tr><td>{_e(l.get('item'))}</td><td>{_e(l.get('category'))}</td><td>{_e(l.get('quantity'))}</td>"
                     f"<td class='n'>{_num(l.get('volume_m3'), 3)}</td><td class='n'>{_num(l.get('mass_t'), 3)}</td>"
                     f"<td>{_e(l.get('basis') or l.get('note'))}</td><td>{_status(l.get('status'))}</td></tr>")
    parts.append("</table></div><ul>" + "".join(f"<li>{_e(n)}</li>" for n in (r.get("quantities") or {}).get("scope_notes", []))
                 + "</ul>")

    # analysis figures
    figs = [(k, cap) for k, cap in (("analysis_bmd_envelope_uls.png", "Bending moment — Envelope ULS (package plot)"),
                                    ("analysis_sfd_envelope_uls.png", "Shear force — Envelope ULS (package plot)"),
                                    ("analysis_deflection_ll.png", "Deflection — 1.0 LL (package plot)"),
                                    ("analysis_grillage.png", "Grillage model")) if plots.get(k)]
    if figs:
        parts.append("<h2>Analysis</h2>" + "".join(_img(plots.get(k), cap) for k, cap in figs))

    # assumptions & warnings
    parts.append("<h2>Assumptions, flags and warnings</h2><ul>")
    for a in r.get("assumptions") or []:
        parts.append(f"<li><b>Assumption:</b> {_e(a)}</li>")
    for f in (v.get("framework") or {}).get("flags") or []:
        parts.append(f"<li><b>Flag:</b> {_e(f)}</li>")
    for w in r.get("warnings") or []:
        parts.append(f"<li><b>Warning:</b> {_e(w)}</li>")
    for n in built_notes or []:
        parts.append(f"<li>Note: {_e(n)}</li>")
    parts.append("</ul>")

    # run stages
    parts.append("<h2>Pipeline stages</h2><table><tr><th>Stage</th><th>Name</th><th>Time (s)</th><th>Status</th></tr>")
    for s in run.get("stages") or []:
        parts.append(f"<tr><td>{_e(s.get('stage'))}</td><td>{_e(s.get('name'))}</td><td class='n'>{_num(s.get('seconds'), 2)}</td>"
                     f"<td>{_e(s.get('status'))}</td></tr>")
    parts.append("</table></main></body></html>")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(p for p in parts if p), encoding="utf-8")
    return path

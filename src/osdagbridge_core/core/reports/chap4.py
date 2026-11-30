from typing import TYPE_CHECKING
from osdagbridge_core.core.utils.common import (
    KEY_SPAN,
    KEY_TS_NO_OF_GIRDERS,
    KEY_SD_DEFL_LIVE_RAW,
    KEY_SD_DEFL_TOTAL_RAW,
    KEY_SD_DEFL_TOTAL,
    KEY_SD_APPLIED_CAMBER,
    load_abbreviation_legend,
)
from osdagbridge_core.core.reports.report_utils import (
    _tex, _fig_embed, render_analysis_demands_table, render_report_table,
)

if TYPE_CHECKING:
    from .report_generator import ReportDataBridge

def ch4_analysis(asum, fig_paths, bridge: "ReportDataBridge"):
    lc_summary  = (asum or {}).get('load_cases', {})
    rxn_summary = (asum or {}).get('reactions',  {})

    def _is_moving(lc_name: str) -> bool:
        n = lc_name.lower()
        return "moving" in n or " pos_" in n

    lc_summary  = {k: v for k, v in lc_summary.items()  if not _is_moving(k)}
    rxn_summary = {k: v for k, v in rxn_summary.items() if not _is_moving(k)}

    def _fmt(val, nd=3):
        try:
            return f"{float(val):.{nd}f}"
        except (TypeError, ValueError):
            return r"---"

    def _merged_row(lc, bm_d, rxn_d):
        bm_d  = bm_d  or {}
        rxn_d = rxn_d or {}
        case, sep, factors = str(lc).partition(": ")  # "BASIC_1: 1.35 DL + ..." -> case ID, then its factors on a second line
        return (
            _tex(case) + (r":\newline " + " + ".join(_tex(term).replace(" ", "~") for term in factors.split(" + ")) if sep else "") + r" & "
            + _fmt(bm_d.get('max_bm'))           + r" & "
            + _tex(bm_d.get('bm_girder', '---')) + r" & "
            + _fmt(bm_d.get('bm_location'))      + r" & "
            + _fmt(bm_d.get('max_sf'))           + r" & "
            + _tex(bm_d.get('sf_girder', '---')) + r" & "
            + _fmt(bm_d.get('sf_location'))      + r" & "
            + _fmt(rxn_d.get('left_kN'))         + r" & "
            + _fmt(rxn_d.get('right_kN'))        + r" \\[6pt]"
        )

    all_lcs = list(lc_summary.keys()) + [k for k in rxn_summary if k not in lc_summary]

    merged_body = ("\n\\hline\n").join(
        _merged_row(lc, lc_summary.get(lc), rxn_summary.get(lc))
        for lc in all_lcs
    ) if all_lcs else r"--- & --- & --- & --- & --- & --- & --- & --- & --- \\[6pt]"

    _span_m         = float(bridge.input_dict.get(KEY_SPAN, 0) or 0)
    _allow_live_mm  = _span_m * 1000.0 / 800.0
    _allow_total_mm = _span_m * 1000.0 / 600.0

    # Find governing girder — worst (max) deflection across all girders
    try:
        n = int(bridge.input_dict.get(KEY_TS_NO_OF_GIRDERS, 1) or 1)
    except (TypeError, ValueError):
        n = 1

    _live_mm = None
    _gov = None  # (net, raw, camber) of the girder with the worst net total
    for _gi in range(1, n + 1):
        # Raw (pre-camber) totals match the deflection plots; the check uses the net total after camber, as Table 5.10 does.
        _l = bridge.output_dict.get(f"{KEY_SD_DEFL_LIVE_RAW}.G{_gi}")
        _t = bridge.output_dict.get(f"{KEY_SD_DEFL_TOTAL_RAW}.G{_gi}")
        if _l is not None:
            _live_mm = max(_live_mm, float(_l)) if _live_mm is not None else float(_l)
        if _t is not None:
            _net = float(bridge.output_dict.get(f"{KEY_SD_DEFL_TOTAL}.G{_gi}", _t))
            _cam = float(bridge.output_dict.get(f"{KEY_SD_APPLIED_CAMBER}.G{_gi}", 0.0))
            if _gov is None or _net > _gov[0]:
                _gov = (_net, float(_t), _cam)

    _fmt_mm          = lambda v: f"{v:.3f} mm" if v is not None else "---"
    _net_mm, _raw_mm, _camber_mm = _gov if _gov is not None else (None, None, None)
    _live_str        = _fmt_mm(_live_mm)
    _allow_live_str  = f"L/800 = {_allow_live_mm:.1f} mm"
    _allow_total_str = f"L/600 = {_allow_total_mm:.1f} mm"
    _live_status     = ("PASS" if _live_mm <= _allow_live_mm else r"\textcolor{red}{FAIL}") if _live_mm is not None else "---"
    _total_status    = ("PASS" if _net_mm <= _allow_total_mm else r"\textcolor{red}{FAIL}") if _net_mm is not None else "---"
    defl_rows = [
        [r"Deflection due to Live Load, $\delta_{LL}$", _live_str],
        [r"Allowable Live Load Deflection ($\Delta_{allow}$)", _allow_live_str],
        ["Live Load Deflection Check Status", _live_status],
        [r"Deflection due to Total Load before camber (DL + LL)", _fmt_mm(_raw_mm)],
        ["Camber applied (DL deflection by default)", _fmt_mm(_camber_mm)],
        [r"Net Total Deflection after camber, $\delta_{total}$", _fmt_mm(_net_mm)],
        [r"Allowable Total Deflection ($\Delta_{allow}$)", _allow_total_str],
        ["Total Load Deflection Check Status", _total_status],
    ]

    # Table 4.2 rows — individual girder reactions, taken straight from the
    # per-girder summary.  The summary's aggregate fields remain available for
    # the existing Table 4.1 and other consumers.
    vertical_support_reactions = bridge.output_dict.get(
        "build_vertical_support_reactions", {}
    )
    girder_labels = []
    for reaction_data in vertical_support_reactions.values():
        for label in reaction_data:
            if label not in girder_labels:
                girder_labels.append(label)

    def _reaction_cell(reaction_data, girder_label, side):
        """Get and format one girder's left or right support reaction."""
        value = (reaction_data or {}).get(girder_label, {}).get(side)
        return _fmt(value)

    rxn_body_parts = []
    for lc, reaction_data in vertical_support_reactions.items():
        girder_rows = []
        for girder_label in girder_labels:
            girder_rows.append(
                " & ".join([
                    _reaction_cell(reaction_data, girder_label, "left_kN"),
                    _reaction_cell(reaction_data, girder_label, "right_kN"),
                ])
            )

        if girder_rows:
            load_case_cell = (
                r"\multirow[c]{" + str(len(girder_rows)) + r"}{=}{"
                r"\parbox[c]{\linewidth}{\centering " + _tex(lc) + "}}"
            )
            rxn_body_parts.extend(
                [
                    (load_case_cell if row_idx == 0 else "") + " & " + girder_label + " & " + row + (
                        r" \\[6pt]" if row_idx == len(girder_rows) - 1 else r" \\*"
                    )
                    for row_idx, (girder_label, row) in enumerate(
                        zip(girder_labels, girder_rows)
                    )
                ]
            )
        else:
            rxn_body_parts.append(
                r"\multirow[c]{1}{=}{\parbox[c]{\linewidth}{\centering "
                + _tex(lc) + r"}} & --- & --- & --- \\[6pt]"
            )

        rxn_body_parts.append(r"\hline")

    rxn_body = "\n".join(rxn_body_parts)
    reaction_header_rows = [[
        "Load Case",
        "Girder",
        "Ra (kN)",
        "Rb (kN)",
    ]]
    reaction_widths = [4.5, 2.5, 4.5, 4.5]
    reaction_align = ["C", "C", "C", "C"]
    # Support reaction schematic matching the reference diagram.
    support_reaction_diagram = r"""
    \begin{figure}[H]
    \centering
    \setlength{\unitlength}{1mm}
    \begin{picture}(110,34)
        \put(0,0){\color{gray}\framebox(110,34){}}
        \put(20,21){\line(1,0){70}}
        \put(20,7){\vector(0,1){12}}
        \put(90,7){\vector(0,1){12}}
        \put(17,3){\makebox(6,3){\small $R_a$}}
        \put(87,3){\makebox(6,3){\small $R_b$}}
    \end{picture}
    \caption*{\small Support reaction schematic showing the upward reactions $R_a$ and $R_b$.}
    \end{figure}
    """
    return r"""
\chapter{Analysis Results}

A grillage model was used for structural analysis. The deck is idealized as a grid of elastic beam elements --- longitudinal members represent the composite steel girders with effective slab, and transverse members represent the slab or cross frames. This section summarizes the critical output from that analysis.

""" + render_analysis_demands_table(merged_body) + r"""

\noindent{\small \textit{Load abbreviations:} """ + _tex("; ".join(load_abbreviation_legend())) + r""".}

\vspace{1em}
\noindent
""" + support_reaction_diagram + r"""

""" + render_report_table(
    "Vertical Support Reactions", [],
    headers=[""] * 4,
    widths=reaction_widths, align=reaction_align,
    longtable=True, escape=False, body_latex=rxn_body + "\n\\hline",
    header_rows=reaction_header_rows) + r"""

""" + render_report_table(
    "Deflection Summary (Live Load & Total Load)", defl_rows,
    headers=["parameter", "value"], widths=[7.0, 8.5],
    align=["L", "L"], longtable=True, escape=False) + r"""

\vspace{1em}
\noindent
""" + _fig_embed(fig_paths.get('bm_envelope'), 'Bending Moment Envelope (Envelope ULS): Max/min BM along span. X-axis: distance from left support (m). Y-axis: Bending Moment (kN-m).', width=r'0.75\textwidth', numbered=True) + r"""
""" + _fig_embed(fig_paths.get('sf_envelope'), 'Shear Force Envelope (Envelope ULS): Max/min SF along span. X-axis: distance from left support (m). Y-axis: Shear Force (kN).', width=r'0.75\textwidth', numbered=True) + r"""
""" + _fig_embed(fig_paths.get('defl_ll'), 'Vertical Deflection D$_y$ (1.0 LL): Maximum deflection along span. Load Case: 1.0 LL, Combination: $D_y$. Nodes shown. Isometric view.', width=r'0.75\textwidth', numbered=True) + r"""
"""


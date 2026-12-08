"""Stage-I plate-girder sizing.

* Web depth from the simplified optimum ``d_w = (β·M / f_yd)^(1/3)`` with
  ``β = d_w / t_w`` set by the target web class (IS 800 Table 2 limit, read from
  the package's own classifier), so ``t_w = d_w / β``.
* Flange area from Salmon & Johnson ``A_f = M / (f_yd·d_w) − A_w / 6``; the flange
  is proportioned so its outstand meets the target flange class (equal top and
  bottom flanges in Stage I).
* Minimum plate thickness (IRC:24 Cl. 504.7.1) and the depth limits L/30 ≤ D_steel,
  L/25 ≤ D_comp (IRC 22 amendment) are enforced by enlarging the section.
* Utilization: moment against the same model, ``M_d = f_yd·(A_f·d_w + A_w·d_w/6)``;
  shear against the package's IRC 22 Cl. 603.3.3.2 simple post-critical resistance.
  If shear governs, the web is thickened.

``f_yd = f_y / γ_m0``. This is bare-steel sizing for the full ULS moment (composite
action ignored) in Stage I; Stage II checks the
composite section with the full design pipeline.

Called by: :mod:`.stage1` (``size_girder`` for every candidate), :mod:`.geometry` and :mod:`.stage2`
(``class_limits``, ``PLATES_MM``, ``SizingRules``).
Core touchpoints (read only): ``IRC22_2014`` classifiers and shear resistance, ``GAMMA_M0_STEEL``,
``SAIL_APPROVED_THICKNESS_VALUES``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from osdagbridge_core.cli.plate_girder.model import GirderSection
from osdagbridge_core.core.utils.codes.irc22_2015 import IRC22_2014
from osdagbridge_core.core.utils.codes.keyfile import GAMMA_M0_STEEL
from osdagbridge_core.core.utils.common import SAIL_APPROVED_THICKNESS_VALUES

CLASS_NAMES = {1: "Plastic", 2: "Compact", 3: "Semi-Compact"}
PLATES_MM = sorted(float(t) for t in SAIL_APPROVED_THICKNESS_VALUES)
WIDTH_STEP_MM = 10.0


@dataclass(frozen=True)
class SizingRules:
    """Rules for Stage-I sizing. Defaults follow the design codes."""

    web_class: int = 3                     # target class of the web (sets β)
    flange_class: int = 3                  # target class of the compression-flange outstand
    min_web_thickness_mm: float = 8.0      # IRC:24 Cl.504.7.1(a); 10 mm for (b)
    min_flange_thickness_mm: float = 8.0
    min_flange_width_mm: float = 200.0     # practical lower bound (not a code value)
    depth_ratio_steel: float = 30.0        # L/30 <= D_steel   (IRC 22 amendment)
    depth_ratio_composite: float = 25.0    # L/25 <= D_comp    (IRC 22 amendment)
    stiffener_spacing_mm: float | None = None   # intermediate stiffeners (None: support stiffeners only)
    discretize: bool = True                # thicknesses from the SAIL list, widths/depth on a 10 mm grid


@dataclass(frozen=True)
class SizedGirder:
    """Result of :func:`size_girder`: the section, design actions and resistances (kN·m, kN), the moment and
    shear utilisations, the web and flange classes, and what governed the depth.
    """
    section: GirderSection
    M_kNm: float
    V_kN: float
    Md_kNm: float
    Vd_kN: float
    u_M: float
    u_V: float
    web_class: str
    flange_class: str
    governing: str            # what set the depth: "optimum" | "depth limit" (+ "shear" if t_w raised)


def _plate(t: float, rules: SizingRules) -> float:
    """Smallest SAIL plate thickness ≥ ``t`` (``t`` itself if not discretising); raises if ``t`` exceeds the
    list.
    """
    if not rules.discretize:
        return t
    for p in PLATES_MM:
        if p >= t - 1e-9:
            return p
    raise ValueError(f"required plate thickness {t:.1f} mm exceeds the SAIL list ({PLATES_MM[-1]:g} mm)")


def _next_plate(t: float, rules: SizingRules) -> float:
    """The next SAIL plate thicker than ``t``."""
    return _plate(t + (1e-6 if rules.discretize else 1.0), rules)


def _width(b: float, rules: SizingRules) -> float:
    """Round a width/depth up to the 10 mm grid (unchanged if not discretising)."""
    return math.ceil(b / WIDTH_STEP_MM - 1e-9) * WIDTH_STEP_MM if rules.discretize else b


def class_limits(fy: float) -> tuple[dict, dict]:
    """(web d/t_w limits, welded flange-outstand b/t_f limits) by class name, from the package classifiers."""
    w = IRC22_2014.cl_603_check_steel_web_classification(1.0, 1.0, fy, 0.0)
    web = {"Plastic": w["plastic_limit"], "Compact": w["compact_limit"], "Semi-Compact": w["semi_compact_limit"]}
    probe = lambda b: IRC22_2014.cl_602_table2_i_outstanding_compression_flange(b, 1.0, fy, "welded")  # noqa: E731
    plastic = probe(1e-6)[2]
    flange = {"Plastic": plastic, "Compact": probe(plastic + 1e-3)[2], "Semi-Compact": probe(1e6)[2]}
    return web, flange


def size_girder(M_kNm: float, V_kN: float, *, fy: float, span_m: float, deck_thickness_mm: float,
                rules: SizingRules = SizingRules()) -> SizedGirder:
    """Size a symmetric welded I-girder for the ULS moment and shear of one girder.

    Iteration (at most 50 passes): t_w from β and the minimum thickness; flange area from Salmon & Johnson;
    t_f from the target outstand class (quadratic), b_f = A_f/t_f on the 10 mm grid (t_f raised if rounding
    broke the class); deepen the web if the depth limits are violated; thicken the web if the shear
    resistance (IRC 22 Cl. 603.3.3.2) is too low. Raises ``RuntimeError`` if it does not converge.
    """
    fyd = fy / GAMMA_M0_STEEL
    web_lim, fl_lim = class_limits(fy)
    beta = web_lim[CLASS_NAMES[rules.web_class]]
    lam = fl_lim[CLASS_NAMES[rules.flange_class]]
    M = M_kNm * 1e6                                                  # N·mm
    d_req = max(span_m * 1000.0 / rules.depth_ratio_steel,
                span_m * 1000.0 / rules.depth_ratio_composite - deck_thickness_mm)

    dw = _width((beta * M / fyd) ** (1.0 / 3.0), rules)
    tw_min = rules.min_web_thickness_mm
    governing = "optimum"
    for _ in range(50):
        tw = _plate(max(dw / beta, tw_min), rules)
        aw = dw * tw
        af = max(M / (fyd * dw) - aw / 6.0, 0.0)
        # A_f = b_f·t_f with (b_f − t_w)/2 = λ·t_f  →  2λ·t_f² + t_w·t_f − A_f = 0
        tf = _plate(max((-tw + math.sqrt(tw * tw + 8.0 * lam * af)) / (4.0 * lam), rules.min_flange_thickness_mm),
                    rules)
        bf = _width(max(af / tf, rules.min_flange_width_mm), rules)
        while (bf - tw) / 2.0 > lam * tf + 1e-9:                    # width rounding broke the class
            tf = _next_plate(tf, rules)
            bf = _width(max(af / tf, rules.min_flange_width_mm), rules)
        if dw + 2 * tf < d_req - 1e-6:                             # Eqs. (8)-(9)
            dw = _width(d_req - 2 * tf, rules)
            governing = "depth limit"
            continue
        vd = IRC22_2014.cl_603_3_3_2_shear_buckling_post_critical(
            Av_mm2=aw, fyw_MPa=fy, d_mm=dw, tw_mm=tw, c_mm=rules.stiffener_spacing_mm,
            stiffeners_at_support_only=rules.stiffener_spacing_mm is None)["Vrd_kN"]
        if V_kN > vd and tw < PLATES_MM[-1]:
            tw_min = _next_plate(tw, rules)
            governing = governing.split(" +")[0] + " + shear"
            continue
        break
    else:
        raise RuntimeError("Stage-I sizing did not converge")

    sec = GirderSection(dw + 2 * tf, bf, tf, bf, tf, tw)
    md = fyd * (bf * tf * dw + aw * dw / 6.0) / 1e6
    web_cls = IRC22_2014.cl_603_check_steel_web_classification(dw, tw, fy, 0.0)["section_class"]
    fl_cls = IRC22_2014.cl_602_table2_i_outstanding_compression_flange((bf - tw) / 2.0, tf, fy, "welded")[0]
    return SizedGirder(sec, M_kNm, V_kN, md, vd, M_kNm / md if md > 0 else math.inf,
                       V_kN / vd if vd > 0 else math.inf, web_cls, fl_cls, governing)

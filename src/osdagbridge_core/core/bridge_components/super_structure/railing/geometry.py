"""
Railing geometry calculations.
Takes dimensions from IRC5_2015 and computes areas only.

@author: Sweta Pal
"""

from osdagbridge_core.core.utils.codes.irc5_2015 import IRC5_2015
from osdagbridge_core.core.utils.common import *
from osdagbridge_core.core.utils.codes.keyfile import KEY_RAILING_TYPE, KEY_FOOTPATH, KEY_CRASH_BARRIER_TYPE

#  BASIC AREA UTILITIES

def trapezoidal_area(top_w, bottom_w, height):
    return ((top_w + bottom_w) / 2) * height

def rectangular_area(width, height):
    return width * height

def post_and_spacer_area(section_area, post_height, spacer_height, spacing):
    return section_area * (post_height + spacer_height) / spacing

def w_beam_area(thickness, dev_length, n):
    return n * thickness * dev_length

def rigid_barrier_with_railing_area(railing):
    """
    IRC 5 Fig 1(a) & 1(b)
    Computes accurate geometric area of rigid crash barrier
    using:
        - 3 trapezoids (same logic as manual calc)
        - Circular segment areas using PPT formula
    railing = "RCC" or "Steel"
    """

    import math

    # RAILING TYPE 
    if railing.lower() == "rcc":
        railing_key = KEY_RAILING_TYPE[0]
        barrier_name = "Rigid Barrier with RCC Railing (Fig 1a)"
    elif railing.lower() == "steel":
        railing_key = KEY_RAILING_TYPE[1]
        barrier_name = "Rigid Barrier with Steel Railing (Fig 1b)"
    else:
        raise ValueError("railing must be RCC or Steel")

    # DIMENSIONS FROM IRC FILE 
    geom = IRC5_2015.cl_109_6_3_shapes(
        barrier_type=KEY_CRASH_BARRIER_TYPE[2],   # Rigid Barrier
        footpath=KEY_FOOTPATH[1],                 # Footpath present
        railing_type=railing_key,
        design_dict={},
        crash_barrier_type=None
    )

    W   = geom[KEY_CB_WIDTH]             # 450
    T   = geom["crash_barrier_top_notch"]         # 175
    M   = geom["crash_barrier_middle_length"]     # 550
    B   = geom["crash_barrier_base_notch"]        # 100
    R1  = geom["crash_barrier_radius1"]           # 50
    R2  = geom["crash_barrier_radius2"]           # 250

    wearing = geom[KEY_WC_THICKNESS]    # 50
    base_effective = B + wearing                  # 150  (same as manual)

    # TRAPEZOID CALCULATIONS (EXACTLY LIKE YOUR NOTEBOOK)

    theta = math.atan(50/950)     # slope tiny angle ≈ 0.052 rad

    L1 = T + 50 + 50 - 400 * theta
    L2 = 225 + 175 + 50 - 150 * theta
    L3 = W

    # Heights
    H1 = 550
    H2 = 250
    H3 = base_effective

    A1 = 0.5 * (T + L1) * H1
    A2 = 0.5 * (L1 + L2) * H2
    A3 = 0.5 * (L2 + L3) * H3

    A_trapezoids = A1 + A2 + A3


    # CURVED SEGMENT AREAS 

    def segment_area(R, theta):
        return (R**2) * (math.tan(theta/2) - theta/2)

    # x = tan⁻¹(50/550)
    x = math.atan(50/550)

    # y = tan⁻¹(175/250)
    y = math.atan(175/250)

    theta_big = y - x          # ≈ 0.52 rad 

    A_big_curve = segment_area(R2, theta_big)

    # θsmall ≈ 0.61  (same logic you used)
    theta_small = math.atan(175/250)
    A_small_curve = segment_area(R1, theta_small)

    A_curve = A_big_curve - A_small_curve

    total_area = A_trapezoids + A_curve

    return {
        "type": barrier_name,
        "barrier_area": round(total_area, 3)
    }


# ─── Dead load ───────────────────────────────────────────────────────────────


def railing_dead_load_kN_m(
    load_kN_per_m: float | None = None,
    width_m: float = DEFAULT_RAILING_WIDTH,
    height_m: float = KEY_RAILING_MIN_HEIGHT[0] / 1000.0,
    unit_weight_kN_m3: float = DEFAULT_CONCRETE_DENSITY,
) -> float:
    """Self weight of a railing (kN/m).

    Parameters
    ----------
    load_kN_per_m : float, optional
        User-specified railing self-weight per unit length (kN/m), used as given.
    width_m, height_m, unit_weight_kN_m3 : float
        The RCC railing of IRC:5-2015 Fig. 1(a): 275 mm wide, 1.1 m high
        (Cl. 109.7.2.3 minimum), in concrete.

    Returns
    -------
    float
        Line load in kN/m: width x height x unit weight. IRC:6-2017 Cl. 206.5
        (150 kg/m) is the design load acting on a railing, not its weight.
    """
    if load_kN_per_m is not None:
        return load_kN_per_m
    # ponytail: solid section; Fig. 1(a) does not dimension the railing's openings, so they are not deducted (an upper bound)
    return width_m * height_m * unit_weight_kN_m3


def railing_load_from_inputs(additional_inputs: dict) -> float | None:
    """Extract user-specified railing load (kN/m) from the additional-inputs dict.

    Returns ``None`` when the key is absent, in which case
    ``railing_dead_load_kN_m()`` gives the IRC:5 Fig. 1(a) RCC railing's weight.
    """
    val = additional_inputs.get(KEY_RL_LOAD_VALUE)
    return float(val) if val is not None else None

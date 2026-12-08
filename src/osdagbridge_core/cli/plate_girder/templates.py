"""Annotated configuration templates (embedded so they ship with the package).

Called by: ``cmd_template`` in :mod:`.app` (writes a template to a file). No core touchpoints.
"""

FULL_TEMPLATE = """\
# =============================================================================
# OsdagBridge plate-girder CLI configuration  (schema_version 1)
# Run:   python -m osdagbridge_core.cli.plate_girder all this_file.yaml
# All numbers below are ILLUSTRATIVE inputs, not design recommendations.
# Units are part of every key name. Keys left out take the OsdagBridge GUI defaults.
# =============================================================================
schema_version: 1

project:
  name: Example 30 m composite plate girder bridge
  designer: ""
  client: ""
  company: ""
  job_number: ""

# -- basic inputs (GUI input dock) ---------------------------------------------
bridge:
  span_m: 30.0                    # software scope 20-45 m
  carriageway_width_m: 7.5        # IRC 5 Cl.104.3.1 minimum enforced by the package validator
  skew_angle_deg: 0.0             # -15 ... +15
  footpath: None                  # None | Single Side | Both Sides
  include_median: false

materials:
  girder: E 350A                  # any grade in Steel_Grade_Properties (IS 2062)
  cross_bracing: E 350A
  end_diaphragm: E 350A
  deck_concrete: M40
  reinforcement: Fe 500

# -- project location (seismic zone factor is used by the analysis) -------------
location:
  method: custom_data             # custom_data | location_name | none
  wind_speed_mps: 44              # 15-100 m/s
  seismic_zone: III               # II | III | IV | V  (Z = 0.10 / 0.16 / 0.24 / 0.36)
  max_temp_c: 45
  min_temp_c: 5
  # method: location_name
  # state: Maharashtra
  # station: Mumbai

# -- transverse layout (re-solved with the package's layout solver) -------------
layout:
  n_girders: 4                    # spacing = W/n, overhang = spacing/2 unless one of the next two is given
  # girder_spacing_m: 2.2
  # deck_overhang_m: 1.0
  deck_thickness_mm: 220          # 100-500 mm (package validator)
  n_cross_bracings: 5             # intermediate cross-frames, spacing = L/(N+1)
                                  # (each cross-frame sits on an intermediate stiffener)

# -- girder design -----------------------------------------------------------------
design:
  mode: Custom                    # Custom: your plates are checked | Optimized: package initial sizing
  girder:                         # applied to every girder; per_girder overrides individual ones
    total_depth_mm: 1600
    top_flange_width_mm: 400
    top_flange_thickness_mm: 25
    bottom_flange_width_mm: 500
    bottom_flange_thickness_mm: 32
    web_thickness_mm: 12
  # per_girder:
  #   G1: {bottom_flange_thickness_mm: 36}
  section_property_precision: gui # gui = 3 significant figures exactly like the desktop app; full = no rounding
  stiffeners:
    intermediate: true
    intermediate_spacing_mm: 1250   # reduced, if needed, to divide L/(N+1) exactly
    intermediate_thickness_mm: 12
    # intermediate_outstand_mm: 180   # default: floor((min b_f - t_w)/2, 5 mm)
    bearing_thickness_mm: 20
    shear_buckling_method: Simple Post Critical   # or Tension Field
  studs:                          # not optimised; checked as given
    diameter_mm: 20
    height_mm: 100
    count_per_section: 2
  # deck:
  #   top_cover_mm: 50
  #   bottom_cover_mm: 50

analysis:
  allow_default_environment: false   # true = run without a location (backend uses Zone II, 33 m/s)
  apply_wind_inputs_to_backend: false

# -- checks added by the CLI on top of the OsdagBridge verdict -----------------------
checks:
  max_section_class: 3            # IS 800 Table 2
  depth_limits: true              # IRC 22 amendment: L/25 <= D_comp, L/30 <= D_steel
  depth_ratio_composite: 25
  depth_ratio_steel: 30
  corrosion_protection: both_sides_accessible   # IRC:24 Cl.504.7.1: (a) -> 8 mm | one_side_inaccessible (b) -> 10 mm
  # min_web_thickness_mm: 8       # optional override of the Cl.504.7.1 minimum
  min_flat_width_mm: 50           # Cl.504.7.4 (stiffener outstands)
  min_angle_legs_mm: [65, 45]     # Cl.504.7.4 (bracing angles)

# -- expert: raw package keys applied last (layout/girder keys are protected) --------
overrides: {}
#   design_options_cont.fatigue.load_cycles: "10000000"

output:
  dir: osdagbridge_runs/{project_slug}_{timestamp}
  json: true
  csv: true
  plots: true
  html_report: true
  pdf_report: true                # needs pdflatex; the .tex is written regardless
  save_state: true
"""

MINIMAL_TEMPLATE = """\
schema_version: 1
project: {name: Minimal example}
bridge: {span_m: 30.0, carriageway_width_m: 7.5}
location: {wind_speed_mps: 44, seismic_zone: III, max_temp_c: 45, min_temp_c: 5}
"""

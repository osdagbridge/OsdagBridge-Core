"""Configuration loading and schema validation for the plate-girder CLI.

Two input forms are supported:

1. **CLI configuration** (``.yaml``/``.yml``/``.json``): a short, unit-explicit
   description of the bridge (see :data:`SCHEMA` and ``templates.py``). It is
   translated into the package's flat input dictionary by
   :mod:`.input_builder`, replicating what the desktop GUI does.

2. **GUI input file** (``.osi``): a YAML dump of the desktop application's
   ``input_dict``. It is used as-is (after the package's own
   ``validate_osi_inputs``), optionally with structured sections or raw
   ``overrides`` from a CLI configuration layered on top (``base_osi:``).

Validation here is *structural* (types, units, allowed values, unknown keys).
Engineering validity (span range, carriageway width, layout feasibility, ...)
is checked later by :mod:`.input_builder`, mostly by delegating to the
package's own ``BridgeInputValidator``.

Called by: :func:`.api._as_config` / :func:`.api.validate` / :func:`.api.run_all`, :mod:`.app` (``keys
--schema``) and :meth:`.model.DesignCase.from_config` (the optimizer's entry point).
Calls: :mod:`.errors` only.
Core touchpoints: none (pure parsing and structural checks).
"""
from __future__ import annotations

import copy
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Field specification engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F:
    """Specification of one configuration field."""

    kind: str                      # float | int | str | bool | mapping | list | any | section
    default: Any = None
    required: bool = False
    choices: tuple | None = None
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""
    doc: str = ""
    children: Mapping[str, "F"] | None = None   # for kind == "section"
    item: "F | None" = None                      # for kind == "mapping" (values) / "list" (items)
    nullable: bool = True


_GIRDER_DIMS = {
    "total_depth_mm": F("float", minimum=200, maximum=3000, unit="mm", doc="Overall steel depth D"),
    "top_flange_width_mm": F("float", minimum=100, maximum=1500, unit="mm"),
    "top_flange_thickness_mm": F("float", minimum=6, maximum=120, unit="mm"),
    "bottom_flange_width_mm": F("float", minimum=100, maximum=1500, unit="mm"),
    "bottom_flange_thickness_mm": F("float", minimum=6, maximum=120, unit="mm"),
    "web_thickness_mm": F("float", minimum=6, maximum=60, unit="mm"),
}

SCHEMA: dict[str, F] = {
    "schema_version": F("int", default=SCHEMA_VERSION, doc="Configuration schema version"),
    "base_osi": F("str", doc="Optional GUI .osi file used as the base input dictionary"),
    "project": F("section", children={
        "name": F("str", default="OsdagBridge CLI design"),
        "designer": F("str", default=""),
        "reviewer": F("str", default=""),
        "client": F("str", default=""),
        "company": F("str", default=""),
        "job_number": F("str", default=""),
        "comments": F("str", default=""),
        "logo_path": F("str"),
    }),
    "bridge": F("section", children={
        "span_m": F("float", minimum=0.0, unit="m", doc="Effective span (software scope 20-45 m)"),
        "carriageway_width_m": F("float", minimum=0.0, unit="m"),
        "skew_angle_deg": F("float", default=0.0, unit="deg"),
        "footpath": F("str", default="None", choices=("None", "Single Side", "Both Sides")),
        "include_median": F("bool", default=False),
        "structure_type": F("str", default="Highway Bridge"),
    }),
    "materials": F("section", children={
        "girder": F("str", doc="IS 2062 grade, e.g. 'E 350A'"),
        "cross_bracing": F("str"),
        "end_diaphragm": F("str"),
        "deck_concrete": F("str", doc="e.g. 'M40'"),
        "reinforcement": F("str", doc="e.g. 'Fe 500'"),
    }),
    "location": F("section", children={
        "method": F("str", default="custom_data", choices=("custom_data", "location_name", "none")),
        "wind_speed_mps": F("float", minimum=15, maximum=100, unit="m/s"),
        "seismic_zone": F("str", choices=("II", "III", "IV", "V")),
        "max_temp_c": F("float", unit="degC"),
        "min_temp_c": F("float", unit="degC"),
        "state": F("str", doc="method=location_name only"),
        "station": F("str", doc="method=location_name only"),
    }),
    "layout": F("section", children={
        "n_girders": F("int", minimum=2, doc="Number of main girders; spacing = W/n, overhang = s/2"),
        "girder_spacing_m": F("float", minimum=0.0, unit="m", doc="Fix spacing (needs n_girders); overhang derived"),
        "deck_overhang_m": F("float", minimum=0.0, unit="m", doc="Fix overhang (needs n_girders); spacing derived"),
        "deck_thickness_mm": F("float", minimum=100, maximum=500, unit="mm"),
        "n_cross_bracings": F("int", minimum=1, doc="Intermediate cross-frames; spacing = L/(N+1), each on a stiffener"),
        "footpath_width_m": F("float", minimum=0.0, unit="m"),
    }),
    "design": F("section", children={
        "mode": F("str", default=None, choices=("Optimized", "Custom"),
                  doc="Default: Custom when girder dimensions are given, else Optimized"),
        "girder": F("section", children=_GIRDER_DIMS),
        "per_girder": F("mapping", item=F("section", children=_GIRDER_DIMS),
                        doc="{G1: {...}, G3: {...}} overrides of 'girder' for individual girders"),
        "section_property_precision": F("str", default="gui", choices=("gui", "full"),
                                        doc="'gui' stores section properties rounded like the "
                                            "desktop app (3 significant figures); 'full' keeps full precision"),
        "stiffeners": F("section", children={
            "intermediate": F("bool", doc="Provide intermediate transverse stiffeners"),
            "intermediate_spacing_mm": F("float", minimum=150, maximum=3000, unit="mm",
                                         doc="Reduced, where needed, to L/((N+1)·k) so the cross-frames sit on stiffeners"),
            "intermediate_thickness_mm": F("float", minimum=4, maximum=60, unit="mm"),
            "intermediate_outstand_mm": F("float", minimum=0, unit="mm"),
            "bearing_count_each_end": F("int", choices=(1, 2, 3, 4)),
            "bearing_spacing_mm": F("float", minimum=20, maximum=150, unit="mm"),
            "bearing_thickness_mm": F("float", minimum=4, maximum=80, unit="mm"),
            "bearing_outstand_mm": F("float", minimum=0, unit="mm"),
            "shear_buckling_method": F("str", choices=("Simple Post Critical", "Tension Field")),
        }),
        "studs": F("section", children={
            "diameter_mm": F("float", minimum=10, maximum=30, unit="mm"),
            "height_mm": F("float", minimum=40, maximum=400, unit="mm"),
            "count_per_section": F("int", minimum=1, maximum=6),
            "transverse_spacing_mm": F("float", minimum=0, unit="mm"),
            "fy_mpa": F("float", minimum=0, unit="MPa"),
            "fu_mpa": F("float", minimum=0, unit="MPa"),
        }),
        "deck": F("section", children={
            "top_cover_mm": F("float", minimum=0, unit="mm"),
            "bottom_cover_mm": F("float", minimum=0, unit="mm"),
            "rebar_dia_min_mm": F("int", choices=(8, 10, 12, 16, 20, 25, 32)),
            "rebar_dia_max_mm": F("int", choices=(8, 10, 12, 16, 20, 25, 32)),
        }),
    }),
    "analysis": F("section", children={
        "allow_default_environment": F("bool", default=False,
                                       doc="Allow running without a project location (backend "
                                           "then silently uses seismic zone II and wind 33 m/s)"),
        "apply_wind_inputs_to_backend": F("bool", default=False,
                                          doc="Also write the short wind keys the backend actually "
                                              "reads (deviates from the GUI, see docs)"),
        "dump_json": F("bool", default=False, doc="Ask the backend to write tools/*.json dumps"),
    }),
    "checks": F("section", children={
        "max_section_class": F("int", default=3, choices=(1, 2, 3, 4),
                               doc=" 1=Plastic, 2= Compact, 3=Semi-compact, 4 = Slender (package classifiers, IS 800 Table 2)"),
        "depth_limits": F("bool", default=True,
                          doc="L/25 <= D_comp, L/30 <= D_steel"),
        "depth_ratio_composite": F("float", default=25.0, minimum=1.0),
        "depth_ratio_steel": F("float", default=30.0, minimum=1.0),
        "corrosion_protection": F("str", default="both_sides_accessible",
                                  choices=("both_sides_accessible", "one_side_inaccessible"),
                                  doc="IRC:24 Cl.504.7.1: (a) both sides accessible/protected -> 8 mm; "
                                      "(b) one side not accessible -> 10 mm minimum"),
        "min_web_thickness_mm": F("float", minimum=0.0, unit="mm",
                                  doc="Override of the Cl.504.7.1 minimum (default from corrosion_protection)"),
        "min_flange_thickness_mm": F("float", minimum=0.0, unit="mm"),
        "min_stiffener_thickness_mm": F("float", minimum=0.0, unit="mm"),
        "min_flat_width_mm": F("float", default=50.0, minimum=0.0, unit="mm",
                               doc="IRC:24 Cl.504.7.4: no flat narrower than 50 mm (stiffener outstands)"),
        "min_angle_legs_mm": F("list", item=F("float"), default=[65.0, 45.0],
                               doc="IRC:24 Cl.504.7.4: no angle smaller than 65 x 45 mm (bracing)"),
    }),
    "overrides": F("mapping", item=F("any"),
                   doc="Raw package keys (e.g. 'design_options_cont.fatigue.load_cycles') "
                       "applied last. Expert use."),
    "output": F("section", children={
        "dir": F("str", default="osdagbridge_runs/{project_slug}_{timestamp}"),
        "json": F("bool", default=True),
        "csv": F("bool", default=True),
        "html_report": F("bool", default=True),
        "pdf_report": F("bool", default=True),
        "plots": F("bool", default=True),
        "save_state": F("bool", default=True,
                        doc="Pickle input/output dictionaries so 'report' can be regenerated without re-running"),
        "report_sections": F("list", item=F("str"),
                             default=["exec_summary", "project_info", "input_parameters", "loads",
                                      "analysis", "design_checks", "drawings", "quantities",
                                      "standards", "design_log_window", "references"]),
    }),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedConfig:
    """A structurally validated configuration plus where it came from."""

    data: dict
    source: Path | None = None
    kind: str = "config"                 # "config" | "osi"
    base_input: dict | None = None       # the .osi dictionary (kind == "osi" or base_osi given)
    warnings: list[str] = field(default_factory=list)

    @property
    def project_name(self) -> str:
        """``project.name`` of the configuration, or ``"bridge"`` (used for the run-folder name)."""
        return str(self.data.get("project", {}).get("name") or "bridge")


def _load_yaml_or_json(path: Path) -> Any:
    """Parse a ``.json``, ``.yaml``/``.yml`` or GUI ``.osi`` file.

    ``.osi`` files are read with ``yaml.FullLoader`` because the desktop application writes them with
    ``yaml.dump``, which can contain Python tags (tuples); everything else uses the safe loader. Raises
    :class:`.errors.ConfigError` on malformed files.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path.name}: invalid JSON ({exc})") from exc
    try:
        import yaml  # PyYAML is already used by the desktop app for .osi files
    except ImportError as exc:  # pragma: no cover - environment problem
        raise ConfigError("PyYAML is required to read YAML/.osi files (pip install pyyaml)") from exc
    try:
        # .osi files written by the GUI use yaml.dump (may contain python tags for tuples)
        loader = yaml.SafeLoader if path.suffix.lower() != ".osi" else yaml.FullLoader
        return yaml.load(text, Loader=loader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML ({exc})") from exc


def load_config(source: str | Path | Mapping[str, Any]) -> LoadedConfig:
    """Load and structurally validate a configuration (path or in-memory mapping).

    Raises :class:`ConfigError` with *all* problems found, not only the first.
    """
    if isinstance(source, Mapping):
        raw, path = copy.deepcopy(dict(source)), None
    else:
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise ConfigError(f"Configuration file not found: {path}")
        raw = _load_yaml_or_json(path)

    if path is not None and path.suffix.lower() == ".osi":
        if not isinstance(raw, dict):
            raise ConfigError(f"{path.name}: an .osi file must contain a mapping (the GUI input dictionary)")
        data = normalize({}, SCHEMA)
        return LoadedConfig(data=data, source=path, kind="osi", base_input=raw)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("The configuration must be a mapping at the top level")

    errors: list[str] = []
    data = _validate_section(raw, SCHEMA, "", errors)
    if errors:
        raise ConfigError(f"{len(errors)} problem(s) in configuration"
                          + (f" {path.name}" if path else ""), details=errors,
                          hint="Run 'python -m osdagbridge_core.cli.plate_girder template' for an annotated example.")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"Unsupported schema_version {data.get('schema_version')!r}; expected {SCHEMA_VERSION}")

    cfg = LoadedConfig(data=data, source=path)
    base = data.get("base_osi")
    if base:
        base_path = Path(base)
        if not base_path.is_absolute() and path is not None:
            base_path = (path.parent / base_path).resolve()
        if not base_path.exists():
            raise ConfigError(f"base_osi file not found: {base_path}")
        base_raw = _load_yaml_or_json(base_path)
        if not isinstance(base_raw, dict):
            raise ConfigError(f"base_osi {base_path.name} does not contain a mapping")
        cfg.base_input = base_raw
        cfg.kind = "config+osi"
    else:
        _require(data, errors)
        if errors:
            raise ConfigError("Missing required configuration values", details=errors)
    return cfg


def _require(data: dict, errors: list[str]) -> None:
    """Fields that are mandatory when no base .osi file supplies them."""
    for sec, key in (("bridge", "span_m"), ("bridge", "carriageway_width_m")):
        if data.get(sec, {}).get(key) is None:
            errors.append(f"{sec}.{key} is required")


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------


def _validate_section(raw: Mapping, spec: Mapping[str, F], prefix: str, errors: list[str]) -> dict:
    """Validate one section of the configuration against its field specifications.

    Unknown keys are reported (with a "did you mean" suggestion); every specified field is validated by
    :func:`_validate_value`. Errors are appended to ``errors`` (all of them are collected, the caller raises
    once) and the returned dictionary has every field, defaults filled in.
    """
    out: dict[str, Any] = {}
    for key in raw:
        if key not in spec:
            close = difflib.get_close_matches(str(key), list(spec), n=1)
            msg = f"unknown key '{prefix}{key}'"
            if close:
                msg += f" (did you mean '{prefix}{close[0]}'?)"
            errors.append(msg)
    for name, fs in spec.items():
        path = f"{prefix}{name}"
        present = name in raw
        value = raw.get(name) if present else None
        out[name] = _validate_value(value, fs, path, errors, present)
    return out


def _validate_value(value: Any, fs: F, path: str, errors: list[str], present: bool = True) -> Any:
    """Validate and coerce one value against its :class:`F` specification.

    Sections recurse into :func:`_validate_section`; mappings and lists validate each item; scalars are
    coerced (:func:`_coerce`) and checked against ``choices``, ``minimum`` and ``maximum``. Missing values
    take the field default. Problems are appended to ``errors``.
    """
    if fs.kind == "section":
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            errors.append(f"'{path}' must be a mapping")
            return {}
        return _validate_section(value, fs.children or {}, path + ".", errors)

    if value is None:
        if fs.required:
            errors.append(f"'{path}' is required")
        return copy.deepcopy(fs.default)

    if fs.kind == "mapping":
        if not isinstance(value, Mapping):
            errors.append(f"'{path}' must be a mapping")
            return {}
        item = fs.item or F("any")
        return {str(k): _validate_value(v, item, f"{path}.{k}", errors) for k, v in value.items()}
    if fs.kind == "list":
        if not isinstance(value, (list, tuple)):
            errors.append(f"'{path}' must be a list")
            return copy.deepcopy(fs.default)
        item = fs.item or F("any")
        return [_validate_value(v, item, f"{path}[{i}]", errors) for i, v in enumerate(value)]
    if fs.kind == "any":
        return value

    coerced = _coerce(value, fs.kind)
    if coerced is _BAD:
        errors.append(f"'{path}' must be of type {fs.kind}, got {value!r}")
        return copy.deepcopy(fs.default)
    if fs.choices is not None and coerced not in fs.choices:
        errors.append(f"'{path}' must be one of {list(fs.choices)}, got {value!r}")
    if fs.kind in ("float", "int"):
        if fs.minimum is not None and coerced < fs.minimum:
            errors.append(f"'{path}' = {coerced} is below the minimum {fs.minimum} {fs.unit}".rstrip())
        if fs.maximum is not None and coerced > fs.maximum:
            errors.append(f"'{path}' = {coerced} exceeds the maximum {fs.maximum} {fs.unit}".rstrip())
    return coerced


_BAD = object()


def _coerce(value: Any, kind: str) -> Any:
    """Convert ``value`` to the requested scalar kind (``str``/``bool``/``int``/``float``).

    Accepts the usual textual forms ("yes"/"true", "12", "3.5"); rejects booleans where numbers are
    expected. Returns the sentinel ``_BAD`` when the value cannot be converted.
    """
    if kind == "str":
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return str(value)
        return _BAD
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("yes", "true", "no", "false"):
            return value.strip().lower() in ("yes", "true")
        return _BAD
    if kind == "int":
        if isinstance(value, bool):
            return _BAD
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                return _BAD
        return _BAD
    if kind == "float":
        if isinstance(value, bool):
            return _BAD
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                return _BAD
        return _BAD
    return value


def normalize(raw: Mapping, spec: Mapping[str, F] = SCHEMA) -> dict:
    """Return ``raw`` with defaults filled in, raising on structural errors."""
    errors: list[str] = []
    data = _validate_section(raw, spec, "", errors)
    if errors:
        raise ConfigError("Invalid configuration", details=errors)
    return data


def describe_schema(spec: Mapping[str, F] = SCHEMA, indent: int = 0) -> str:
    """Plain-text listing of every configuration field (``keys --schema``)."""
    lines: list[str] = []
    pad = "  " * indent
    for name, fs in spec.items():
        bits = [fs.kind]
        if fs.unit:
            bits.append(fs.unit)
        if fs.choices:
            bits.append("one of " + "/".join(map(str, fs.choices)))
        if fs.default not in (None, {}, []):
            bits.append(f"default {fs.default!r}")
        lines.append(f"{pad}{name}: [{', '.join(bits)}] {fs.doc}".rstrip())
        if fs.kind == "section" and fs.children:
            lines.append(describe_schema(fs.children, indent + 1))
        elif fs.kind == "mapping" and fs.item is not None and fs.item.kind == "section":
            lines.append(f"{pad}  <name>:")
            lines.append(describe_schema(fs.item.children or {}, indent + 2))
    return "\n".join(lines)

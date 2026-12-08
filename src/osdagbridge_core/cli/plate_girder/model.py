"""Typed input model: a design case built from independent, practical inputs.

    DesignCase = Superstructure + Materials + Site (+ any other configuration sections)

Only quantities a designer actually chooses are fields. Everything that follows from
them (girder spacing, deck overhang, overall width, section properties, stiffener
defaults, material properties) is derived by the existing OsdagBridge code when the
case is built, exactly as for a YAML configuration:

    DesignCase ──to_config()──► configuration dict ──build_input──► package input_dict

so the object adds no second translation layer to the package keys. Engineering
limits are left to the package validators; the model only checks types and
internal consistency.

Typical use::

    case = DesignCase(
        superstructure=Superstructure(span_m=30, carriageway_width_m=7.5, n_girders=4,
                                      deck_thickness_mm=220,
                                      girder=GirderSection(1600, 400, 25, 500, 32, 12)),
        site=Site(wind_speed_mps=44, seismic_zone="III", max_temp_c=45, min_temp_c=5))
    built = case.build()                     # validated input_dict (+ provenance, notes)
    case5 = case.with_(n_girders=5)          # a new case; dependents re-derived on build
    api.run_all(case5)                       # the CLI workflow accepts a DesignCase directly

Called by: user scripts and the optimizer (every Stage-I/II candidate is a :class:`DesignCase` derived from
a base case with :meth:`DesignCase.with_`; ``GirderSection`` and ``Stiffeners`` are used by
``optimizer.sizing``, ``geometry`` and ``stage2``). :func:`.api.run_all` accepts a ``DesignCase`` in place
of a file.
Calls: :func:`.config.load_config` and :func:`.input_builder.build_input`.
Core touchpoints: none directly (only through :mod:`.input_builder`).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping

__all__ = ["GirderSection", "Stiffeners", "Superstructure", "Materials", "Site", "DesignCase"]


def _positive(obj, *names: str) -> None:
    """Raise ``ValueError`` if any of the named attributes of ``obj`` is given (not ``None``) and not > 0."""
    for n in names:
        v = getattr(obj, n)
        if v is not None and not v > 0:
            raise ValueError(f"{type(obj).__name__}.{n} must be > 0, got {v!r}")


@dataclass(frozen=True)
class GirderSection:
    """Welded plate-girder section (mm)."""

    total_depth_mm: float
    top_flange_width_mm: float
    top_flange_thickness_mm: float
    bottom_flange_width_mm: float
    bottom_flange_thickness_mm: float
    web_thickness_mm: float

    def __post_init__(self):
        """Check that every plate dimension is positive and the web depth is positive."""
        _positive(self, *(f.name for f in fields(self)))
        if self.web_depth_mm <= 0:
            raise ValueError("GirderSection: flange thicknesses exceed the total depth")

    @property
    def web_depth_mm(self) -> float:
        """Clear web depth d = D − t_f,top − t_f,bot (mm)."""
        return self.total_depth_mm - self.top_flange_thickness_mm - self.bottom_flange_thickness_mm

    @property
    def area_mm2(self) -> float:
        """Steel cross-section area of the two flanges and the web (mm²)."""
        return (self.top_flange_width_mm * self.top_flange_thickness_mm
                + self.bottom_flange_width_mm * self.bottom_flange_thickness_mm
                + self.web_depth_mm * self.web_thickness_mm)


@dataclass(frozen=True)
class Stiffeners:
    """Transverse stiffeners. ``None`` fields keep the package defaults."""

    intermediate: bool = True
    intermediate_spacing_mm: float | None = None
    intermediate_thickness_mm: float | None = None
    bearing_thickness_mm: float | None = None

    def __post_init__(self):
        """Check that the given stiffener spacing and thicknesses are positive."""
        _positive(self, "intermediate_spacing_mm", "intermediate_thickness_mm", "bearing_thickness_mm")


@dataclass(frozen=True)
class Superstructure:
    """Layout and girder geometry, independent inputs only.

    Girder spacing, deck overhang and overall width are derived by the package
    layout solver from ``n_girders`` and the carriageway/footpath/median layout.
    ``girder=None`` lets the package size the girders (design mode *Optimized*);
    otherwise the given section is checked (mode *Custom*). ``exterior_girder``
    optionally gives the two outer girders their own section.
    """

    span_m: float
    carriageway_width_m: float
    n_girders: int
    deck_thickness_mm: float
    girder: GirderSection | None = None
    exterior_girder: GirderSection | None = None
    skew_angle_deg: float = 0.0
    footpath: str = "None"                 # None | Single Side | Both Sides
    footpath_width_m: float | None = None
    include_median: bool = False
    n_cross_bracings: int | None = None   # intermediate cross-frames; None = package default
    stiffeners: Stiffeners | None = None

    def __post_init__(self):
        """Check positivity, ``n_girders`` an integer ≥ 2, ``exterior_girder`` only together with ``girder``,
        and ``n_cross_bracings`` ≥ 1 when given.
        """
        _positive(self, "span_m", "carriageway_width_m", "deck_thickness_mm", "footpath_width_m")
        if isinstance(self.n_girders, bool) or int(self.n_girders) != self.n_girders or self.n_girders < 2:
            raise ValueError(f"Superstructure.n_girders must be an integer >= 2, got {self.n_girders!r}")
        if self.exterior_girder is not None and self.girder is None:
            raise ValueError("Superstructure.exterior_girder needs girder (the interior section) as well")
        if self.n_cross_bracings is not None and self.n_cross_bracings < 1:
            raise ValueError("Superstructure.n_cross_bracings must be >= 1")


@dataclass(frozen=True)
class Materials:
    """IS 2062 / concrete / rebar grade names. ``None`` keeps the package default."""

    girder: str | None = "E 350A"
    deck_concrete: str | None = "M40"
    reinforcement: str | None = "Fe 500"
    cross_bracing: str | None = None
    end_diaphragm: str | None = None


@dataclass(frozen=True)
class Site:
    """Project location: either the four custom values, or a weather-station name."""

    wind_speed_mps: float | None = None
    seismic_zone: str | None = None           # II | III | IV | V
    max_temp_c: float | None = None
    min_temp_c: float | None = None
    state: str | None = None
    station: str | None = None

    def __post_init__(self):
        """Require either all four custom values or a weather station (``state`` + ``station``)."""
        custom = (self.wind_speed_mps, self.seismic_zone, self.max_temp_c, self.min_temp_c)
        if self.station is None and any(v is None for v in custom):
            raise ValueError("Site needs wind_speed_mps, seismic_zone, max_temp_c and min_temp_c, "
                             "or state + station")


# configuration-dict paths the model owns (everything else is kept in DesignCase.extra)
_GIRDER_KEYS = tuple(f.name for f in fields(GirderSection))
_DERIVED_LAYOUT = ("girder_spacing_m", "deck_overhang_m")


def _drop_none(d: dict) -> dict:
    """Copy of ``d`` without the keys whose value is ``None`` (``None`` means "use the package default")."""
    return {k: v for k, v in d.items() if v is not None}


def _deep_merge(base: dict, over: Mapping) -> dict:
    """Merge ``over`` into ``base`` recursively (nested mappings merged, other values deep-copied); returns
    ``base``.
    """
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


@dataclass(frozen=True)
class DesignCase:
    """A complete design input: the superstructure plus everything held fixed.

    ``extra`` carries any further configuration sections unchanged (``design.studs``,
    ``design.deck``, ``checks``, ``analysis``, ``overrides``, ``output``, ...), using the
    same structure as the YAML configuration.
    """

    superstructure: Superstructure
    site: Site
    materials: Materials = field(default_factory=Materials)
    project_name: str = "OsdagBridge design case"
    extra: Mapping[str, Any] = field(default_factory=dict)

    # ---- derived cases ------------------------------------------------------------
    def with_(self, **superstructure_changes) -> "DesignCase":
        """A copy with some superstructure fields changed (dependents re-derive on build)."""
        return replace(self, superstructure=replace(self.superstructure, **superstructure_changes))

    # ---- configuration dict ----------------------------------------------------------
    def to_config(self) -> dict:
        """The configuration dictionary of this case (the same structure as a YAML file).

        ``extra`` is copied first and the model's own sections (project, bridge, materials, layout,
        location, design) are merged on top. Design mode is *Custom* when a girder section is given, else
        *Optimized*; an exterior section is written as ``per_girder`` for G1 and G<n>.
        """
        s = self.superstructure
        cfg = _deep_merge({}, self.extra)
        own: dict[str, Any] = {
            "schema_version": 1,
            "project": {"name": self.project_name},
            "bridge": {"span_m": s.span_m, "carriageway_width_m": s.carriageway_width_m,
                       "skew_angle_deg": s.skew_angle_deg, "footpath": s.footpath,
                       "include_median": s.include_median},
            "materials": _drop_none(asdict(self.materials)),
            "layout": _drop_none({"n_girders": int(s.n_girders), "deck_thickness_mm": s.deck_thickness_mm,
                                  "n_cross_bracings": s.n_cross_bracings,
                                  "footpath_width_m": s.footpath_width_m}),
            "location": (_drop_none({"method": "location_name", "state": self.site.state,
                                     "station": self.site.station})
                         if self.site.station is not None else
                         {"method": "custom_data", "wind_speed_mps": self.site.wind_speed_mps,
                          "seismic_zone": self.site.seismic_zone, "max_temp_c": self.site.max_temp_c,
                          "min_temp_c": self.site.min_temp_c}),
            "design": {"mode": "Custom" if s.girder is not None else "Optimized"},
        }
        if s.girder is not None:
            own["design"]["girder"] = asdict(s.girder)
        if s.exterior_girder is not None:
            ext = asdict(s.exterior_girder)
            own["design"]["per_girder"] = {"G1": ext, f"G{int(s.n_girders)}": dict(ext)}
        if s.stiffeners is not None:
            own["design"]["stiffeners"] = _drop_none(asdict(s.stiffeners))
        return _deep_merge(cfg, own)

    @classmethod
    def from_config(cls, source: str | Path | Mapping[str, Any]) -> "DesignCase":
        """Create a case from a YAML/JSON file or a configuration dict (same structure).

        The sections the model owns are moved into the typed fields; everything else stays in ``extra``.
        Raises ``ValueError`` if the configuration gives a derived layout value (girder spacing or
        overhang), lacks ``layout.n_girders``, or has per-girder sections other than one common exterior
        section.
        """
        from .config import load_config
        data = copy.deepcopy(load_config(source).data)
        b, lay, des = data.pop("bridge", {}), data.pop("layout", {}), data.get("design", {})
        bad = [k for k in _DERIVED_LAYOUT if lay.get(k) is not None]
        if bad:
            raise ValueError(f"layout.{bad[0]} is derived from n_girders in a DesignCase; remove it")
        if lay.get("n_girders") is None:
            raise ValueError("layout.n_girders is required for a DesignCase")
        n = int(lay.pop("n_girders"))

        girder = des.pop("girder", None)
        girder = GirderSection(**{k: girder[k] for k in _GIRDER_KEYS}) if girder else None
        exterior = None
        per = des.pop("per_girder", None) or {}
        if per:
            keys = set(per)
            if not keys <= {"G1", f"G{n}"} or (len(keys) == 2 and per["G1"] != per[f"G{n}"]):
                raise ValueError("design.per_girder: a DesignCase supports one exterior section for G1 and "
                                 f"G{n} only")
            ext = dict(girder and {k: getattr(girder, k) for k in _GIRDER_KEYS} or {}, **next(iter(per.values())))
            exterior = GirderSection(**{k: ext[k] for k in _GIRDER_KEYS})
        des.pop("mode", None)

        stiff = des.get("stiffeners") or {}
        own_stiff = {f.name: stiff.pop(f.name) for f in fields(Stiffeners) if stiff.get(f.name) is not None}
        stiffeners = Stiffeners(**own_stiff) if own_stiff else None

        loc = data.pop("location", {}) or {}
        site = Site(**{k: loc.get(k) for k in ("wind_speed_mps", "seismic_zone", "max_temp_c", "min_temp_c",
                                               "state", "station")})
        mats = data.pop("materials", {}) or {}
        materials = Materials(**{f.name: mats.get(f.name) for f in fields(Materials)})
        project = data.get("project", {}) or {}
        name = project.pop("name", None) or cls.project_name

        ss = Superstructure(span_m=b["span_m"], carriageway_width_m=b["carriageway_width_m"], n_girders=n,
                            deck_thickness_mm=lay.pop("deck_thickness_mm"), girder=girder,
                            exterior_girder=exterior, skew_angle_deg=b.get("skew_angle_deg", 0.0),
                            footpath=b.get("footpath", "None"), footpath_width_m=lay.pop("footpath_width_m", None),
                            include_median=b.get("include_median", False),
                            n_cross_bracings=lay.pop("n_cross_bracings", None), stiffeners=stiffeners)
        data.pop("schema_version", None)
        if lay:
            data["layout"] = {k: v for k, v in lay.items() if v is not None}
        return cls(superstructure=ss, site=site, materials=materials, project_name=name, extra=data)

    # ---- package input -------------------------------------------------------------
    def build(self):
        """Validated package input (``BuiltInput``: input_dict, provenance, notes, ...)."""
        from .config import load_config
        from .input_builder import build_input
        return build_input(load_config(self.to_config()))

    def to_yaml(self, path: str | Path) -> Path:
        """Write :meth:`to_config` to ``path`` as YAML (folders created); returns the path."""
        import yaml
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_config(), sort_keys=False), encoding="utf-8")
        return p

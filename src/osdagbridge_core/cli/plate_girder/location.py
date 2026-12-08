"""Project location (wind speed, seismic zone, shade-air temperatures).

The GUI stores ``input_dict["project.location"]`` as the dictionary returned by
``ProjectLocationDialog.get_selected_location()``::

    {"method": "custom_data" | "location_name" | "map",
     "data": {...},
     "weather_data": {"wind_speed", "zone", "z_value", "max_temp", "min_temp"},
     "display_text": str, "show_display": bool}

Only ``weather_data["z_value"]`` is consumed by the design pipeline
(``PlateGirderBridge.add_seismic_loads``). This module builds the same
structure headlessly, validating custom data with the package's own
``BridgeInputValidator.validate_custom_weather_data``.

Called by: :func:`.input_builder.build_input` (step 7: ``build_location``) and
``input_builder._final_validation`` (``z_value_of``).
Core touchpoints (read only): ``plate_girder.validator.BridgeInputValidator.validate_custom_weather_data``;
``core.data.project_location.database.Database`` (weather lookup by state/station). The GUI's
``ProjectLocationDialog`` was only used as the reference for the dictionary layout; it is not imported.
"""
from __future__ import annotations

import os
import tempfile
from typing import Any

from osdagbridge_core.core.bridge_types.plate_girder.validator import BridgeInputValidator

from .errors import InputValidationError

# Same mapping as ProjectLocationDialog (_zone_to_z), IRC 6:2017 Table 16 zone factors
ZONE_TO_Z = {"II": "0.10", "III": "0.16", "IV": "0.24", "V": "0.36"}


def _fmt(v: Any) -> str:
    """The GUI stores the custom-data entries as the text typed in the boxes."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def build_location(cfg: dict) -> tuple[dict | None, list[str]]:
    """Return ``(project_location_dict_or_None, notes)`` for a ``location:`` section.

    Methods: ``none`` (no location; the backend then uses its defaults), ``custom_data`` (wind speed,
    seismic zone and shade-air temperatures given directly; validated with the package validator; the zone
    is converted to Z with :data:`ZONE_TO_Z`) and ``location_name`` (state and station looked up with
    :func:`lookup_station`). An all-empty ``custom_data`` section is treated as ``none``.
    """
    method = (cfg or {}).get("method") or "custom_data"
    notes: list[str] = []
    if method == "none":
        return None, notes

    if method == "custom_data":
        wind, zone = cfg.get("wind_speed_mps"), cfg.get("seismic_zone")
        tmax, tmin = cfg.get("max_temp_c"), cfg.get("min_temp_c")
        if all(v is None for v in (wind, zone, tmax, tmin)):
            return None, notes
        missing = [n for n, v in (("wind_speed_mps", wind), ("seismic_zone", zone),
                                  ("max_temp_c", tmax), ("min_temp_c", tmin)) if v is None]
        if missing:
            raise InputValidationError("Incomplete location data",
                                       details=[f"location.{m} is required for method custom_data" for m in missing])
        ok, msg = BridgeInputValidator().validate_custom_weather_data(_fmt(wind), str(zone), _fmt(tmax), _fmt(tmin))
        if not ok:
            raise InputValidationError(f"Invalid location data: {msg}")
        weather = {"wind_speed": _fmt(wind), "zone": str(zone), "z_value": ZONE_TO_Z.get(str(zone), ""),
                   "max_temp": _fmt(tmax), "min_temp": _fmt(tmin)}
        return {"method": "custom_data", "data": {}, "weather_data": weather,
                "display_text": "", "show_display": False, "custom_weather_data": dict(weather)}, notes

    if method == "location_name":
        state, station = cfg.get("state"), cfg.get("station")
        if not state or not station:
            raise InputValidationError("location.state and location.station are required for method location_name")
        weather = lookup_station(str(state), str(station))
        notes.append(f"Location looked up from the package weather database: {station}, {state}")
        return {"method": "location_name", "data": {"state": state, "district": station},
                "weather_data": weather, "display_text": f"{station}, {state}", "show_display": True}, notes

    raise InputValidationError(f"Unsupported location.method {method!r}")


def lookup_station(state: str, station: str) -> dict:
    """Look a station up in the package's weather database (built from ``schema.sql``).

    The database is materialised in a temporary directory so the package
    folder is never written to.
    """
    from osdagbridge_core.core.data.project_location.database import Database

    db_file = os.path.join(tempfile.gettempdir(), "osdagbridge_cli_weather.sqlite")
    db = Database(db_file)
    try:
        db.connect()
        data = db.get_weather_data_by_state_station(state, station)
        if not data:
            options = db.get_stations_by_state(state) if hasattr(db, "get_stations_by_state") else []
            raise InputValidationError(
                f"Station {station!r} in state {state!r} not found in the weather database",
                details=[f"stations in {state}: {', '.join(options[:40])}" + (" ..." if len(options) > 40 else "")]
                if options else [])
    finally:
        db.close()
    zone = str(data.get("zone") or "").replace("Zone", "").strip()
    weather = {"wind_speed": data.get("wind_speed"), "zone": zone,
               "z_value": data.get("z_value") if data.get("z_value") is not None else ZONE_TO_Z.get(zone, ""),
               "max_temp": data.get("max_temp"), "min_temp": data.get("min_temp")}
    missing = [k for k in ("wind_speed", "zone", "max_temp", "min_temp") if weather.get(k) in (None, "")]
    if missing:
        raise InputValidationError(f"Weather database has no {', '.join(missing)} for {station}, {state}",
                                   hint="Use location.method: custom_data instead.")
    return weather


def z_value_of(project_location: Any) -> float | None:
    """The seismic zone factor the backend will read (None when absent)."""
    if isinstance(project_location, dict):
        try:
            return float((project_location.get("weather_data") or {}).get("z_value"))
        except (TypeError, ValueError):
            return None
    return None

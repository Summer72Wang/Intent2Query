"""Map-aware predicate evaluation using intersection zone polygons.

Evaluates point-in-polygon tests per timestep for agents against zone
geometry. Returns boolean arrays of shape (T,) suitable for robustness
computation.

If zone data is absent, predicates return None with a warning instead of
crashing.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from intent2query.world.schemas import AgentTrack

# Shapely is optional; only required when zone data is present.
try:
    from shapely.geometry import Polygon
    from shapely import contains_xy as _contains_xy

    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False


# Zone data format: list of dicts with at least:
#   {"zone_type": str, "coords": list[list[float]], ...}
# coords are [[x, y], [x, y], ...]
ZoneData = list[dict[str, Any]]


def evaluate_map_predicate(
    predicate: str,
    track: AgentTrack,
    zones: Optional[ZoneData],
    params: dict[str, Any] | None = None,
) -> tuple[Optional[np.ndarray], list[str]]:
    """Evaluate a map predicate for a track against zone polygons.

    Returns:
        (result_array, warnings) where result_array is a boolean ndarray
        of shape (T,), or None if zones are unavailable.
    """
    warnings: list[str] = []

    if zones is None:
        warnings.append(f"Map predicate '{predicate}': no zone data available")
        return None, warnings

    if not _HAS_SHAPELY:
        warnings.append(f"Map predicate '{predicate}': shapely not installed")
        return None, warnings

    # Determine target zone type
    zone_type = _zone_type_for_predicate(predicate, params)
    if zone_type is None:
        warnings.append(f"Map predicate '{predicate}': could not determine zone type")
        return None, warnings

    # Filter zones by type
    matching = [z for z in zones if z.get("zone_type") == zone_type]
    if not matching:
        warnings.append(
            f"Map predicate '{predicate}': no zones of type '{zone_type}' found"
        )
        return np.zeros(track.num_samples, dtype=bool), warnings

    # Build polygon objects for vectorized point-in-polygon
    polys = []
    for z in matching:
        poly = None
        if "polygon" in z and isinstance(z["polygon"], Polygon):
            poly = z["polygon"]
        elif "geom" in z and isinstance(z["geom"], Polygon):
            poly = z["geom"]
        else:
            coords = z.get("coords", [])
            if len(coords) >= 3:
                poly = Polygon(coords)
        if poly is not None and poly.is_valid:
            polys.append(poly)

    if not polys:
        warnings.append(f"Map predicate '{predicate}': no valid polygons for '{zone_type}'")
        return np.zeros(track.num_samples, dtype=bool), warnings

    # Use UTM coordinates if available, else local sensor frame
    if track.utm_x is not None and track.utm_y is not None:
        xs, ys = track.utm_x, track.utm_y
    else:
        xs, ys = track.x, track.y
        warnings.append(
            f"Map predicate '{predicate}': using local coords (no UTM); "
            f"results may be inaccurate"
        )

    # Vectorized point-in-polygon using Shapely 2.x contains_xy
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    result = np.zeros(track.num_samples, dtype=bool)
    for poly in polys:
        result |= _contains_xy(poly, xs_arr, ys_arr)

    return result, warnings


def _zone_type_for_predicate(
    predicate: str, params: dict[str, Any] | None
) -> Optional[str]:
    """Map a predicate name to its required zone type."""
    _PREDICATE_ZONE_MAP = {
        "in_crosswalk": "xwalk",
        "in_sidewalk": "sidewalk",
        "in_pedwait": "pedwait",
        "on_stopbar": "stopbar",
    }
    if predicate in _PREDICATE_ZONE_MAP:
        return _PREDICATE_ZONE_MAP[predicate]
    if predicate == "inside" and params:
        return params.get("zone_type")
    return None

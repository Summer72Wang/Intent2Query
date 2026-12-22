"""STL template mining of the QBE-STL baseline (Table 15): every template and threshold of the
library is scored on the labeled examples, and the one with the highest F1 is kept."""
from __future__ import annotations


STL_TEMPLATE_LIBRARY: list[tuple[str, str, str, str, list[float]]] = [
    # -- Stopping / speed ---
    (
        "vehicle_stops",
        "F[0,T]( speed(v) < theta )",
        "min_speed_vehicle",
        "lt",
        [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0],
    ),
    (
        "any_agent_stops",
        "F[0,T]( speed(x) < theta )",
        "min_speed_any",
        "lt",
        [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0],
    ),
    (
        "fast_agent",
        "F[0,T]( speed(x) > theta )",
        "max_speed_any",
        "gt",
        [5.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0],
    ),
    (
        "always_moving",
        "G[0,T]( speed(x) >= theta )",
        "min_speed_any",
        "gt",
        [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    ),
    # -- Acceleration ---
    (
        "hard_brake",
        "F[0,T]( accel(x) <= theta )",
        "min_accel_any",
        "lt",
        [-8.0, -6.0, -4.5, -3.5, -2.5, -2.0, -1.5, -1.0],
    ),
    (
        "strong_accel",
        "F[0,T]( accel(x) >= theta )",
        "max_accel_any",
        "gt",
        [1.0, 1.5, 2.0, 2.5, 3.5, 4.5, 6.0],
    ),
    # -- Heading / turning ---
    (
        "turning",
        "F[0,T]( heading_change(x) > theta )",
        "max_heading_change",
        "gt",
        [10.0, 15.0, 20.0, 25.0, 35.0, 45.0, 60.0, 90.0],
    ),
    (
        "straight",
        "G[0,T]( heading_change(x) < theta )",
        "max_heading_change",
        "lt",
        [5.0, 10.0, 15.0, 20.0, 25.0],
    ),
    # -- Proximity ---
    (
        "close_encounter",
        "F[0,T]( distance(x, y) <= theta )",
        "min_pairwise_dist",
        "lt",
        [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0],
    ),
    (
        "well_separated",
        "G[0,T]( distance(x, y) > theta )",
        "min_pairwise_dist",
        "gt",
        [3.0, 5.0, 10.0, 15.0, 20.0, 30.0],
    ),
    (
        "ped_near_vehicle",
        "F[0,T]( distance(ped, veh) < theta )",
        "min_ped_veh_dist",
        "lt",
        [2.0, 3.0, 5.0, 7.0, 10.0, 15.0],
    ),
    # -- Closing speed ---
    (
        "fast_approach",
        "F[0,T]( closing_speed(x, y) > theta )",
        "max_closing_speed",
        "gt",
        [2.0, 5.0, 8.0, 10.0, 15.0, 20.0],
    ),
    # -- Speed change ---
    (
        "large_speed_change",
        "F[0,T]( |speed_change(x)| > theta )",
        "max_speed_change",
        "gt",
        [2.0, 3.0, 5.0, 7.0, 10.0, 15.0],
    ),
    # -- Density / composition ---
    (
        "crowded",
        "num_agents >= theta",
        "num_agents",
        "gt",
        [3.0, 5.0, 8.0, 10.0, 15.0, 20.0],
    ),
    (
        "has_pedestrians",
        "num_pedestrians >= theta",
        "num_pedestrians",
        "gt",
        [1.0, 2.0, 3.0, 5.0],
    ),
]


def _evaluate_stl_template(
    signal_val: float,
    direction: str,
    threshold: float,
) -> bool:
    """Classify a single scene with the given template and threshold."""
    if direction == "lt":
        return signal_val < threshold
    else:  # "gt"
        return signal_val > threshold


def _mine_best_template(
    pos_signals: list[dict[str, float]],
    neg_signals: list[dict[str, float]],
) -> tuple[str, str, str, str, float, float]:
    """Grid-search over all templates x thresholds; return best by F1.

    Returns:
        (template_name, formula_str, signal_key, direction, threshold, train_f1)
    """
    best: tuple[str, str, str, str, float, float] = (
        "none", "true", "", "gt", 0.0, 0.0,
    )
    best_f1 = -1.0

    for tpl_name, formula, sig_key, direction, thresholds in STL_TEMPLATE_LIBRARY:
        for theta in thresholds:
            tp = sum(
                1 for s in pos_signals
                if _evaluate_stl_template(s[sig_key], direction, theta)
            )
            fp = sum(
                1 for s in neg_signals
                if _evaluate_stl_template(s[sig_key], direction, theta)
            )
            fn = len(pos_signals) - tp
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

            if f1 > best_f1:
                best_f1 = f1
                best = (tpl_name, formula, sig_key, direction, theta, f1)

    return best

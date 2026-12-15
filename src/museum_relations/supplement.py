"""Secondary contrast definitions for independently eligible observations."""

import numpy as np

from .reference_stat import validated_matrix


def focal_context(residuals, identities, position):
    scores = validated_matrix(residuals)
    if (len(identities) != len(scores) or len(set(identities)) != len(identities)
            or not 0 <= position < len(scores) or len(scores) < 4):
        raise ValueError("Supply an eligible complete wall of distinct physical artwork identities")
    neighbors = [adjacent for adjacent in (position - 1, position + 1)
                 if 0 <= adjacent < len(scores)]
    possible = np.arange(len(scores)) != position
    actual = float(scores[position, neighbors].mean())
    reference = float(scores[position, possible].mean())
    return {"object_id": identities[position], "n": len(scores), "degree": len(neighbors),
            "neighbors": [identities[index] for index in neighbors],
            "actual": actual, "reference": reference, "centered": actual - reference}


def context_change(first, second):
    if first["object_id"] != second["object_id"]:
        raise ValueError("Both episodes must refer to the same physical ObjectID")
    a, b = set(first["neighbors"]), set(second["neighbors"])
    diff_actual = second["actual"] - first["actual"]
    diff_reference = second["reference"] - first["reference"]
    return {"centered_change": diff_actual - diff_reference, "actual_change": diff_actual,
            "reference_change": diff_reference, "neighbor_overlap": len(a & b),
            "neighbor_turnover": 1 - len(a & b) / len(a | b)}


def rectified_gap_ratio(left_quad, right_quad, *, same_outer_plane, calibration_verified):
    if not (same_outer_plane and calibration_verified):
        return None
    left, right = np.asarray(left_quad, dtype=float), np.asarray(right_quad, dtype=float)
    for quad in (left, right):
        if quad.shape != (4, 2) or not np.isfinite(quad).all() or np.ptp(quad[:, 0]) <= 0:
            return None
    gap = float(right[:, 0].min() - left[:, 0].max())
    return gap / ((np.ptp(left[:, 0]) + np.ptp(right[:, 0])) / 2) if gap >= 0 else None

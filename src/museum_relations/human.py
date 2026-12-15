"""Independent response scoring for the blinded E0b experiment."""

from collections import defaultdict

import numpy as np


def midrank_distance(discovery, candidate):
    group_scores = []
    for name, values in discovery.items():
        columns = np.asarray(values, dtype=float)
        if columns.ndim != 2 or columns.shape[1] != len(candidate[name]):
            raise ValueError("Feature-group layout differs from the discovery reference")
        scores = []
        for column, distance in zip(columns.T, candidate[name]):
            finite = np.sort(column[np.isfinite(column)])
            if len(finite) < 2 or finite[0] == finite[-1]:
                continue
            if distance is None or not np.isfinite(distance):
                return None
            scores.append((np.searchsorted(finite, distance, side="left")
                           + np.searchsorted(finite, distance, side="right")) / (2 * len(finite)))
        if scores:
            group_scores.append(np.mean(scores))
    return float(np.mean(group_scores)) if group_scores else None


def agreement(choice, prediction):
    if choice == "difficult":
        return None
    if choice not in {"left", "right", "similar"} or prediction not in {"left", "right", "tie"}:
        raise ValueError("Unknown human response or model decision")
    return 0.5 if choice == "similar" or prediction == "tie" else float(choice == prediction)


def crossed_reweight_intervals(indices, scores, rater_count, *, draws, seed):
    """Return percentile bounds for triplet means under crossed exponential weights."""
    if draws < 1:
        raise ValueError("Use at least one reweighting draw")
    rng = np.random.default_rng(seed)
    weights = rng.exponential(size=(draws, rater_count + len(scores)))
    triplet_weights = weights[:, rater_count:]
    combined = np.zeros((draws, scores[0].shape[1]))
    for triplet, (idx, values) in enumerate(zip(indices, scores, strict=True)):
        rater_weights = weights[:, idx]
        averages = (rater_weights @ values) / rater_weights.sum(axis=1, keepdims=True)
        combined += averages * triplet_weights[:, triplet, None]
    estimates = combined / triplet_weights.sum(axis=1, keepdims=True)
    return np.quantile(estimates, [.025, .975], axis=0).T


def evaluate(responses, predictions, *, draws=2000, seed, independent_triplets):
    if not independent_triplets:
        raise ValueError("Shared works require a separate frozen dependence model")
    valid = defaultdict(list)
    difficult, used, repeats = 0, set(), 0
    triplets_seen = set()
    for row in responses:
        rater, triplet = row["rater_id"], row["triplet_id"]
        if row.get("is_repeat"):
            repeats += 1
            continue
        key = (rater, triplet)
        if key in used or not row.get("blinded") or row.get("record_origin") != "human":
            raise ValueError("First responses must be unique, human and blinded")
        used.add(key)
        triplets_seen.add(triplet)
        ai = agreement(row["response"], predictions[triplet]["ai"])
        comparator = agreement(row["response"], predictions[triplet]["low_level"])
        if ai is None:
            difficult += 1
        else:
            valid[triplet].append((rater, ai, comparator))
    if not valid:
        return {"status": "not_run" if not used else "no_valid_responses",
                "ai_agreement": None, "paired_difference": None, "difficult": difficult}
    triplets = [valid[key] for key in sorted(valid)]
    raters = {rater: index for index, rater in enumerate(sorted({r for rows in triplets for r, _, _ in rows}))}
    indices = [np.array([raters[value[0]] for value in rows]) for rows in triplets]
    scores = [np.array([[ai, low, ai - low] for _, ai, low in rows]) for rows in triplets]
    observed = np.mean([items.mean(axis=0) for items in scores], axis=0)
    intervals = crossed_reweight_intervals(indices, scores, len(raters), draws=draws, seed=seed)
    return {"status": "computed", "ai_agreement": float(observed[0]),
            "low_level_agreement": float(observed[1]), "paired_difference": float(observed[2]),
            "intervals": intervals.tolist(),
            "difficult": difficult, "first_responses": len(used),
            "difficult_fraction": difficult / len(used), "triplets": len(triplets),
            "all_difficult_triplets": len(triplets_seen) - len(triplets),
            "valid_raters": len(raters), "test_retest_excluded": repeats}

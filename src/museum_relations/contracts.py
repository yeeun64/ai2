"""Readiness, invariant cache inputs, and observed wall eligibility."""

from collections import defaultdict
from pathlib import Path

from .io import fingerprint, sha256


ROLES = {"pilot", "discovery", "confirmation"}
OBSERVED = {"reviewed", "adjudicated"}
EXTERNAL_ARTIFACTS = {
    "source_manifest", "scope_identity", "source_permissions", "human_wall_reviews",
    "human_responses", "ethics_decision", "human_design", "weights_registry",
    "cuda_verified", "discovery_identity", "meaningful_effect_decision",
    "validated_decisions", "split_proposal", "corroborating_sources", "human_domain_review",
}


def validate_dag(stages):
    producers = {}
    for stage, rule in stages.items():
        if not rule["roles"] or not set(rule["roles"]) <= ROLES:
            raise ValueError(f"Invalid stage roles for {stage}")
        for output in rule["produces"]:
            if output in producers:
                raise ValueError(f"Duplicate producer for {output}")
            producers[output] = stage
    for stage, rule in stages.items():
        for artifact in rule["requires"]:
            name = artifact.removeprefix("design:")
            if name not in producers and name not in EXTERNAL_ARTIFACTS:
                raise ValueError(f"{stage} has an unknown input {artifact}")
            if artifact.startswith("design:") and rule["roles"] != ["confirmation"]:
                raise ValueError(f"Design aliases are confirmation-only: {stage}")
    for stage in ("T006.fit", "T006.simulate", "T006.freeze"):
        if stages[stage]["roles"] != ["discovery"]:
            raise ValueError(f"{stage} must run only in discovery")
    visited, visiting = set(), set()

    def visit(stage):
        if stage in visiting:
            raise ValueError(f"Dependency cycle at {stage}")
        if stage not in visited:
            visiting.add(stage)
            for artifact in stages[stage]["requires"]:
                if artifact in producers:
                    visit(producers[artifact])
            visiting.remove(stage)
            visited.add(stage)
    for stage in stages:
        visit(stage)


def stage_readiness(stages, role, local_artifacts, resolved_design):
    if role not in ROLES:
        raise ValueError(f"Unknown role {role}")
    return {stage: {
        "allowed": role in rule["roles"],
        "missing": [key for key in rule["requires"]
                    if (key[7:] not in resolved_design if key.startswith("design:")
                        else key not in local_artifacts)]}
        for stage, rule in stages.items()}


def resolve_design(root, artifacts):
    root = Path(root).resolve()
    valid = set()
    for key, artifact in artifacts.items():
        path = (root / artifact["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != artifact["sha256"]:
            raise ValueError(f"Missing or changed frozen design artifact {key}")
        valid.add(key)
    return valid


def artifact_key(stage, run_scope, code, config, inputs, *, annotation=None, model=None,
                 weights=None, preprocess=None, protocol=None, split=None):
    return fingerprint(dict(stage=stage, scope=run_scope, code=code, config=config,
                            inputs=inputs, annotation=annotation, model=model, weights=weights,
                            preprocess=preprocess, protocol=protocol, split=split))


def check_split(discovery, confirmation):
    if len(discovery) != len(set(discovery)) or len(confirmation) != len(set(confirmation)):
        raise ValueError("Duplicate ExhibitionID in a split")
    if set(discovery) & set(confirmation):
        raise ValueError("Discovery and confirmation overlap")


def check_preprocess(model):
    if model["padding_attention_mask"] or model["mask_token_replacement"]:
        raise ValueError("DINOv2 padding does not use masks")
    if model["resolution"] % 14:
        raise ValueError("DINOv2 resolution must be divisible by patch size")


def oom_retry(previous):
    if previous["batch"] <= 1:
        raise RuntimeError("blocked_resource: CUDA OOM at batch 1")
    return {**previous, "batch": max(1, previous["batch"] // 2)}


def path_instances(wall):
    unique = {}
    for node in wall["instances"]:
        if node["wall_id"] != wall["wall_id"]:
            raise ValueError("Instance/wall foreign key mismatch")
        key = node["instance_id"]
        value = {k: v for k, v in node.items() if k != "source_photo_ids"}
        if key in unique and unique[key] != value:
            raise ValueError("Conflicting observations of an artwork instance")
        unique[key] = value
    order = sorted(unique.values(), key=lambda node: node["slot"])
    slots = [node["slot"] for node in order]
    if len(slots) != len(set(slots)):
        raise ValueError("Two distinct instances claim the same slot")
    return order


def observed_edges(wall):
    nodes = path_instances(wall)
    return [(a["instance_id"], b["instance_id"]) for a, b in zip(nodes, nodes[1:])
            if b["slot"] == a["slot"] + 1]


def exclusion_reasons(wall, minimum=4):
    nodes = path_instances(wall)
    reasons = []
    if wall.get("state_conflict") or wall.get("state_basis") in {None, "unresolved"}:
        reasons.append("unverified_state")
    if (wall.get("coverage") != "complete_wall" or not wall.get("full_hanging_area_observed")
            or not wall.get("both_wall_bounds") or not wall.get("single_row")
            or not wall.get("one_plane") or not wall.get("source_photo_ids")):
        reasons.append("incomplete_single_row")
    if wall.get("annotation_status") not in OBSERVED:
        reasons.append("unreviewed_wall")
    if len(nodes) < minimum:
        reasons.append("too_few_instances")
    if len(observed_edges(wall)) != len(nodes) - 1:
        reasons.append("missing_slots")
    if any(n.get("identity_resolution") != "exact_object" or not n.get("object_id")
           or n.get("identity_source") in {None, "model_candidate_only", "unknown"}
           or n.get("annotation_status") not in OBSERVED for n in nodes):
        reasons.append("unresolved_identity")
    if any(not n.get("canonical_sha256") for n in nodes):
        reasons.append("missing_canonical")
    if any(not n.get("series_review_complete") or n.get("series_relation") != "none_documented"
           for n in nodes):
        reasons.append("series_or_unknown")
    return reasons


def repeated_wall_evidence(records):
    photo_sets = defaultdict(set)
    for wall in records:
        key = (wall["exhibition_id"], wall["state_id"], wall["wall_id"])
        if wall.get("state_conflict"):
            raise ValueError("Display-state conflict requires human adjudication")
        photo_sets[key].update(wall["source_photo_ids"])
    return photo_sets

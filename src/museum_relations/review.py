"""Installation review queues and independent measurement scoring."""

from pathlib import Path
import csv
import io
import json

from .io import atomic_write, sha256, write_json


def audit_review_submissions(photo_manifest, files):
    """Check source links and format while preserving independent reviewer records."""
    wall_schema = json.loads(Path("schemas/wall.schema.json").read_text())["properties"]
    instance_schema = wall_schema["instances"]["items"]["properties"]
    enums = {name: wall_schema[name]["enum"] for name in ("coverage", "state_basis")}
    enums.update({name: instance_schema[name]["enum"]
                  for name in ("identity_resolution", "identity_source", "series_relation")})
    expected_fields = set(next(csv.reader(Path("templates/annotation_fields.csv").read_text().splitlines())))
    photos = {r["photo_id"]: r for r in map(json.loads, Path(photo_manifest).read_text().splitlines())
              if r["byte_acquisition"] == "verified"}
    issues, inputs, seen = [], [], set()
    reviewed = {}
    for path in sorted(map(Path, files)):
        report = {"filename": str(path), "sha256": sha256(path), "rows": 0}
        inputs.append(report)
        pending = {}
        issue_count = len(issues)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            try:
                columns = reader.fieldnames or []
                if not expected_fields <= set(columns) or len(columns) != len(set(columns)):
                    raise ValueError("Invalid review CSV header")
                for row in reader:
                    report["rows"] += 1
                    try:
                        reviewer, photo_id, record_id = _review_row(row, photos, enums)
                        key = (reviewer, record_id)
                        if key in seen or key in pending:
                            raise ValueError("Duplicate record ID for this reviewer")
                        pending[key] = photo_id
                    except (ValueError, KeyError, TypeError) as error:
                        issues.append({"file": str(path), "line": reader.line_num, "reason": str(error)})
                if len({reviewer for reviewer, _ in pending}) > 1:
                    raise ValueError("Use one reviewer code per submission file")
            except (ValueError, csv.Error) as error:
                issues.append({"file": str(path), "line": max(1, reader.line_num), "reason": str(error)})
        if len(issues) == issue_count:
            seen.update(pending)
            for (reviewer, _), photo_id in pending.items():
                reviewed.setdefault(photo_id, set()).add(reviewer)
    status = "format_errors" if issues else ("format_checked" if reviewed else "waiting_annotation")
    return {"status": status, "review_files": len(inputs), "reviewer_rows": sum(r["rows"] for r in inputs),
            "accepted_format_photos": len(reviewed),
            "photos_with_two_or_more_reviewer_codes": sum(len(codes) >= 2 for codes in reviewed.values()),
            "issues": issues, "inputs": inputs, "photos_manifest_sha256": sha256(photo_manifest),
            "adjudicated_walls": None, "empirical_adjacency": False}


def _review_row(row, photos, enums):
    if None in row or None in row.values():
        raise ValueError("CSV row column count differs from its header")
    reviewer, record_id, wall_id, state_id = (row[k].strip() for k in
                                             ("reviewer_code", "record_id", "wall_id", "state_id"))
    if not all((reviewer, record_id, wall_id, state_id)):
        raise ValueError("Reviewer, record, wall and state IDs are required")
    photo_id = int(row["photo_id"])
    if photo_id not in photos or photos[photo_id]["exhibition_id"] != int(row["exhibition_id"]):
        raise ValueError("Photo ID and exhibition ID must match the verified MAID inventory")
    if any(row[key] and row[key] not in values for key, values in enums.items()):
        raise ValueError("Unknown review category in coverage, state, identity or series")
    if row["slot"] and int(row["slot"]) < 0:
        raise ValueError("Slot must be a nonnegative integer")
    if row["object_id"] and int(row["object_id"]) <= 0:
        raise ValueError("ObjectID must be positive")
    if row["identity_resolution"] == "exact_object" and not row["object_id"]:
        raise ValueError("Exact object identification requires ObjectID")
    if row["identity_resolution"] == "unresolved" and row["object_id"]:
        raise ValueError("Leave ObjectID empty for an unresolved instance")
    if row["elapsed_ms"] and int(row["elapsed_ms"]) < 0:
        raise ValueError("Review duration must be nonnegative")
    if row["bbox_xyxy"]:
        box = json.loads(row["bbox_xyxy"])
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
            raise ValueError("Bounding box must be a JSON array with four numbers")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= photos[photo_id]["width"] and 0 <= y0 < y1 <= photos[photo_id]["height"]):
            raise ValueError("Bounding box must be inside the verified source image")
    return reviewer, photo_id, record_id


def prepare_queue(photo_manifest, output):
    output = Path(output)
    photos = [json.loads(line) for line in Path(photo_manifest).read_text().splitlines() if line]
    fields = ["review_queue_id", "exhibition_id", "photo_id", "source_url", "page_state",
              "image_available", "annotation_status", "role"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    for item in photos:
        writer.writerow({"review_queue_id": f"{item['exhibition_id']}-{item['photo_id']}",
                         **{key: item[key] for key in fields[1:5]},
                         "image_available": item["byte_acquisition"] == "verified",
                         "annotation_status": "not_reviewed", "role": "pilot"})
    atomic_write(output / "installations_for_review.csv", stream.getvalue())
    result = {"candidate_photos": len(photos), "independent_reviewers": None,
              "gold_walls": None, "e0a": "not_run", "e0b": "not_run"}
    write_json(output / "review_packet_status.json", result)
    return result


def assess_wall(predicted, adjudicated):
    if (adjudicated["origin"] != "human" or len(set(adjudicated["independent_reviewers"])) < 2
            or not adjudicated.get("adjudicated")):
        raise ValueError("Wall gold requires independent human reviews and adjudication")
    ref, candidate = adjudicated["objects"], predicted["objects"]
    common = ref.keys() & candidate.keys()
    identified = [key for key in common if ref[key] is not None and candidate[key] is not None]
    edge_set = lambda row: {tuple(sorted(pair)) for pair in row["edges"]}
    actual_edges, proposed_edges = edge_set(adjudicated), edge_set(predicted)
    true_positive = len(actual_edges & proposed_edges)
    return {"missed_objects": len(ref.keys() - candidate.keys()),
            "false_objects": len(candidate.keys() - ref.keys()),
            "jointly_identified": len(identified),
            "matched_identity": sum(ref[key] == candidate[key] for key in identified),
            "identity_unresolved_gold": sum(ref[key] is None for key in ref),
            "identity_unresolved_candidate": sum(candidate[key] is None for key in candidate),
            "edge_true_positive": true_positive,
            "edge_false_positive": len(proposed_edges - actual_edges),
            "edge_false_negative": len(actual_edges - proposed_edges),
            "edge_precision": true_positive / len(proposed_edges) if proposed_edges else None,
            "edge_recall": true_positive / len(actual_edges) if actual_edges else None}

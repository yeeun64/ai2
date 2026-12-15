"""Join verified official exhibition and installation-photo metadata."""

from collections import Counter
from datetime import date
import json
from pathlib import Path
import re

from .io import sha256, write_json, write_jsonl


PHOTO_URL = re.compile(r"https://www\.moma\.org/calendar/exhibitions/(\d+)/installation_images/(\d+)")


def run_inventory(scope_path, evidence_path, output):
    scope = json.loads(Path(scope_path).read_text())
    evidence = json.loads(Path(evidence_path).read_text())
    scope_rows = {row["exhibition_id"]: row for row in scope["exhibitions"]}
    seen_exhibitions, seen_photos = set(), set()
    photo_rows, reports = [], []
    for item in evidence["exhibitions"]:
        exhibition_id = item["exhibition_id"]
        if exhibition_id in seen_exhibitions or exhibition_id not in scope_rows:
            raise ValueError(f"Duplicate or out-of-scope exhibition {exhibition_id}")
        seen_exhibitions.add(exhibition_id)
        if scope_rows[exhibition_id]["source_url"] != item["url"]:
            raise ValueError(f"URL does not match the frozen pilot scope: {exhibition_id}")
        for record in item["photos"]:
            matched = PHOTO_URL.fullmatch(record["url"])
            if not matched or not record["url"].startswith(f'{item["url"]}/installation_images/'):
                raise ValueError("Photo URL must belong to the same official exhibition")
            photo_id = int(matched.group(2))
            if photo_id in seen_photos:
                raise ValueError(f"Duplicate installation-photo ID {photo_id}")
            seen_photos.add(photo_id)
            photo_rows.append({"exhibition_id": exhibition_id, "photo_id": photo_id,
                               "source_url": record["url"], "page_state": record["page_state"],
                               "archive_code": record.get("archive_code"),
                               "source_role": "installation",
                               "byte_acquisition": "not_acquired", "sha256": None,
                               "width": None, "height": None, "captured_on": None,
                               "rights": "Research access and publication rights tracked separately"})
        total, enumerated = item["reported_count"], len(item["photos"])
        if total is not None and enumerated > total:
            raise ValueError(f"More photo links than reported total: {exhibition_id}")
        reports.append({"exhibition_id": exhibition_id, "advertised": total,
                        "enumerated_urls": enumerated,
                        "unresolved_links": total - enumerated if total is not None else None,
                        "url": item["url"], "inventory_state": item["inventory_state"]})
    if set(scope_rows) != seen_exhibitions:
        raise ValueError("Each selected exhibition requires a source attempt or explicit missing record")
    output = Path(output)
    write_jsonl(output / "photo_manifest.jsonl", photo_rows)
    result = {"exhibitions_attempted": len(reports),
              "exhibitions_with_advertised_images": sum((r["advertised"] or 0) > 0 for r in reports),
              "photos_advertised": sum(r["advertised"] or 0 for r in reports),
              "photo_urls_enumerated": len(photo_rows),
              "detail_pages_reachable": sum(p["page_state"] == "detail_reachable" for p in photo_rows),
              "photo_bytes_acquired": 0,
              "state_count": None, "eligible_walls": None, "unique_artworks": None,
              "adjacent_pairs": None, "empirical_adjacency": False,
              "inventory_evidence_sha256": sha256(evidence_path), "by_exhibition": reports}
    write_json(output / "photo_inventory_audit.json", result)
    return result


def inspect_local_image(path, expected_sha256):
    from PIL import Image
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(128).lstrip()
    if prefix.startswith((b"<", b"version https://git-lfs.github.com/spec/")):
        raise ValueError("HTML/LFS is not an image")
    if sha256(path) != expected_sha256:
        raise ValueError("Local image has an unexpected SHA-256")
    with Image.open(path) as decoded:
        decoded.verify()
    with Image.open(path) as decoded:
        decoded.load()
        return {"width": decoded.width, "height": decoded.height,
                "mode": decoded.mode, "format": decoded.format, "sha256": expected_sha256}


def import_installations(inventory_path, import_path, output):
    root = Path.cwd().resolve()
    inventory = [json.loads(line) for line in Path(inventory_path).read_text().splitlines() if line]
    inventory_by_id = {row["photo_id"]: row for row in inventory}
    if len(inventory_by_id) != len(inventory):
        raise ValueError("Photo inventory contains duplicate photo IDs")

    imports = [json.loads(line) for line in Path(import_path).read_text().splitlines() if line]
    if not imports:
        raise ValueError("The installation import manifest has no records")
    verified = {}
    for record in imports:
        photo_id = record["photo_id"]
        if photo_id in verified or photo_id not in inventory_by_id:
            raise ValueError(f"Duplicate or unregistered photo ID {photo_id}")
        row = inventory_by_id[photo_id]
        if row["source_url"] != record["source_url"]:
            raise ValueError(f"Incorrect official source URL for {photo_id}")
        if not record["provenance"].strip() or not record["research_access_basis"].strip():
            raise ValueError(f"Source and research access basis are required for {photo_id}")
        path = (root / record["local_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Installation image {photo_id} is outside the project")
        captured = record.get("captured_on")
        if captured is not None:
            date.fromisoformat(captured)
        image = inspect_local_image(path, record["sha256"])
        verified[photo_id] = {**row, **image, "byte_acquisition": "verified",
                              "captured_on": captured,
                              "local_path": str(path.relative_to(root)),
                              "source_provenance": record["provenance"],
                              "rights": record["research_access_basis"]}

    hashes = Counter(r["sha256"] for r in verified.values())
    for row in verified.values():
        row["identical_bytes_in_import"] = hashes[row["sha256"]]
    combined = [verified.get(row["photo_id"], row) for row in inventory]
    output = Path(output)
    write_jsonl(output / "photo_manifest.jsonl", combined)
    result = {"status": "verified", "role": "pilot_installation_import",
              "import_manifest_sha256": sha256(import_path), "inventory_sha256": sha256(inventory_path),
              "image_bytes_verified": len(verified),
              "unique_image_hashes": len(hashes),
              "photos_pending_import": len(inventory) - len(verified),
              "exhibitions_with_image_bytes": len({r["exhibition_id"] for r in verified.values()}),
              "human_adjudication": "waiting_annotation", "empirical_adjacency": False}
    write_json(output / "installation_import_audit.json", result)
    return result

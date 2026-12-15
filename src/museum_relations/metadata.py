"""Pinned official MoMA snapshots and unique-exhibition sampling frame."""

from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .io import fingerprint, sha256, write_json, write_jsonl


EXHIBITION_FIELDS = ("ExhibitionTitle", "ExhibitionBeginDate", "ExhibitionEndDate",
                     "ExhibitionURL", "ExhibitionNumber")
ARTWORK_FIELDS = ("ObjectID", "ConstituentID", "Title", "Date", "Medium",
                  "Classification", "Height (cm)", "Width (cm)", "ImageURL", "URL")


def verify_snapshot(path, source, required_fields):
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(256).lstrip().lower()
    if prefix.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"{path} is a Git LFS pointer")
    if prefix.startswith(b"<"):
        raise ValueError(f"{path} appears to be HTML/XML")
    if path.stat().st_size != source["size"] or sha256(path) != source["sha256"]:
        raise ValueError(f"{path} fails the pinned byte count or SHA-256")

    def rows():
        with path.open(encoding=source["encoding"], newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames is None or not set(required_fields) <= set(reader.fieldnames):
                raise ValueError(f"Missing required CSV columns in {path}")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Inconsistent CSV columns at line {reader.line_num}")
                yield reader.line_num, row
    return rows()


def exhibition_date(raw):
    return datetime.strptime(raw, "%m/%d/%Y").date().isoformat() if raw else None


def exhibition_url(raw):
    if not raw:
        return None
    value = urlsplit(raw if "://" in raw else f"https://{raw}")
    if (value.scheme not in {"http", "https"} or value.netloc not in {"moma.org", "www.moma.org"}
            or not value.path.startswith("/calendar/exhibitions/")):
        raise ValueError(f"Invalid official exhibition URL {raw}")
    return urlunsplit(("https", "www.moma.org", value.path, value.query, ""))


def parse_exhibitions(path, source):
    grouped = defaultdict(Counter)
    missing_ids = []
    total = 0
    participant_links = set()
    for line, row in verify_snapshot(path, source, ("ExhibitionID", "ConstituentID", *EXHIBITION_FIELDS)):
        total += 1
        exhibition_id, constituent_id = row["ExhibitionID"], row["ConstituentID"]
        signature = tuple(row[name] for name in EXHIBITION_FIELDS)
        if not exhibition_id:
            missing_ids.append({"row_end_line": line, **dict(zip(EXHIBITION_FIELDS, signature))})
            continue
        if not exhibition_id.isascii() or not exhibition_id.isdecimal():
            raise ValueError(f"Invalid ExhibitionID at line {line}")
        if constituent_id:
            if not constituent_id.isascii() or not constituent_id.isdecimal():
                raise ValueError(f"Invalid ConstituentID at line {line}")
            participant_links.add((int(exhibition_id), int(constituent_id)))
        grouped[int(exhibition_id)][signature] += 1

    frame, conflicts, invalid_dates = [], [], []
    for exhibition_id, variants in sorted(grouped.items()):
        if len(variants) > 1:
            conflicts.append({"exhibition_id": exhibition_id, "variants": [
                {**dict(zip(EXHIBITION_FIELDS, variant)), "rows": count}
                for variant, count in sorted(variants.items())
            ]})
            continue
        (title, begin, end, url, number), count = next(iter(variants.items()))
        begin_date, end_date = exhibition_date(begin), exhibition_date(end)
        if begin_date is None or (end_date and end_date < begin_date):
            invalid_dates.append({"exhibition_id": exhibition_id, "begin": begin, "end": end})
            continue
        frame.append({"exhibition_id": exhibition_id, "title": title, "start_date": begin_date,
                      "end_date": end_date, "number": number, "source_url": exhibition_url(url),
                      "source_rows": count, "photo_inventory_state": "not_started",
                      "prescreen": "not_reviewed"})

    audit = {"raw_rows": total, "valid_unique_exhibition_ids": len(grouped),
             "missing_id_rows": len(missing_ids), "frame_exhibitions": len(frame),
             "title_date_url_number_conflicts": len(conflicts), "invalid_date_order": len(invalid_dates),
             "frame_missing_url": sum(row["source_url"] is None for row in frame),
             "frame_missing_end_date": sum(row["end_date"] is None for row in frame),
             "unique_exhibition_constituent_links": len(participant_links),
             "artwork_join_status": "not_run", "encoding": source["encoding"]}
    return frame, audit, missing_ids, conflicts, invalid_dates, participant_links


def pilot_scope(frame, config):
    selected = []
    strata_counts = {}
    for first, last in config["strata"]:
        stratum = f"{first}-{last}"
        eligible = [record for record in frame if first <= int(record["start_date"][:4]) <= last]
        strata_counts[stratum] = len(eligible)
        if len(eligible) < config["pilot_per_stratum"]:
            raise ValueError(f"Insufficient exhibitions in {stratum}")
        # Hash-ranking is reproducible across Python versions without random module state.
        ordered = sorted(eligible, key=lambda row: fingerprint(
            [config["seed"], stratum, row["exhibition_id"]]))
        selected.extend({**row, "stratum": stratum, "selection_rank": rank}
                        for rank, row in enumerate(ordered[:config["pilot_per_stratum"]], 1))
    return {"scope_id": "pilot-v1", "role": "pilot", "split_version": "pilot-v1",
            "seed": config["seed"], "frame_sha256": fingerprint(frame),
            "source_commit": config["sources"]["exhibitions"]["commit"],
            "prescreen_applied": False, "strata_frame_counts": strata_counts,
            "method": "Ascending SHA-256 of canonical JSON [seed, stratum, ExhibitionID]",
            "exhibition_ids": [row["exhibition_id"] for row in selected],
            "exhibitions": selected}


def collection_audit(path, source, exhibition_links):
    objects = set()
    works_with_image_url = 0
    collection_constituents = set()
    for line, row in verify_snapshot(path, source, ARTWORK_FIELDS):
        object_id = row["ObjectID"]
        if not object_id.isascii() or not object_id.isdecimal() or int(object_id) in objects:
            raise ValueError(f"Missing, invalid, or duplicate ObjectID at line {line}")
        objects.add(int(object_id))
        works_with_image_url += bool(row["ImageURL"].strip())
        for value in row["ConstituentID"].split(","):
            value = value.strip()
            if value:
                if not value.isascii() or not value.isdecimal():
                    raise ValueError(f"Invalid artwork ConstituentID at line {line}")
                collection_constituents.add(int(value))
    exhibition_constituents = {constituent for _, constituent in exhibition_links}
    return {"artworks": len(objects), "works_with_image_url": works_with_image_url,
            "catalog_constituents": len(collection_constituents),
            "linked_constituent_namespace_overlap": len(collection_constituents & exhibition_constituents),
            "artwork_attribution_from_exhibition_constituent": "forbidden",
            "canonical_image_access_tested": False}


def run_metadata(config, exhibitions, collection, output, *, public_only):
    output = Path(output)
    frame, audit, missing, conflicts, dates, links = parse_exhibitions(
        exhibitions, config["sources"]["exhibitions"])
    scope = pilot_scope(frame, config)
    write_jsonl(output / "exhibitions.jsonl", frame)
    if not public_only:
        write_jsonl(output / "missing_exhibition_id_rows.jsonl", missing)
    write_json(output / "frame_exclusions.json", {"conflicts": conflicts, "invalid_dates": dates})
    write_json(output / "scope_manifest.json", scope)
    status = "blocked_source"
    if collection and Path(collection).is_file():
        audit["collection"] = collection_audit(collection, config["sources"]["collection"], links)
        audit["artwork_join_status"] = "constituent_cardinality_audited"
        status = "completed"
    else:
        audit["collection"] = None
    write_json(output / "metadata_audit.json", {**audit, "status": status,
               "frame_sha256": scope["frame_sha256"], "sources": config["sources"]})
    return audit

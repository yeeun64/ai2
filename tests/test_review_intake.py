import csv
import json
from pathlib import Path
import tempfile
import unittest

from museum_relations.review import audit_review_submissions


class ReviewIntakeTests(unittest.TestCase):
    def test_distinct_reviewer_codes_and_unknown_instance(self):
        fields = Path("templates/annotation_fields.csv").read_text().strip().split(",")
        scratch_root = Path(".scratch")
        scratch_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch_root) as scratch:
            root = Path(scratch)
            manifest = root / "photos.jsonl"
            manifest.write_text(json.dumps({"photo_id": 1, "exhibition_id": 7, "width": 60,
                                            "height": 40, "byte_acquisition": "verified"}) + "\n")

            def submit(code, box):
                path = root / f"{code}.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow({"record_id": "r1", "reviewer_code": code, "photo_id": 1,
                                     "exhibition_id": 7, "wall_id": "w", "state_id": "s", "slot": 2,
                                     "identity_resolution": "unresolved", "bbox_xyxy": json.dumps(box)})
                return path

            first = submit("A", [0, 0, 30, 30])
            second = submit("B", [0, 0, 61, 30])
            invalid = audit_review_submissions(manifest, [first, second])
            self.assertEqual(invalid["status"], "format_errors")
            self.assertEqual(invalid["photos_with_two_or_more_reviewer_codes"], 0)

            submit("B", [0, 0, 30, 29])
            valid = audit_review_submissions(manifest, [first, second])
            self.assertEqual(valid["status"], "format_checked")
            self.assertEqual(valid["photos_with_two_or_more_reviewer_codes"], 1)
            self.assertEqual(valid["reviewer_rows"], 2)
            self.assertIsNone(valid["adjudicated_walls"])
